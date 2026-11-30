"""Rebuild fused reduction expressions from the graph's recorded data inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ..._utils._record_group_table import record_member
from .._protocols.tinygrad import _realize_program
from .._validation_shared import replay_payload
from ._raw_labels import _final_to_raw_labels
from ._rules import RNG_UOP_NAMES
from ._uop_graph import _uop_name

__tl_layer__ = "L2"


@dataclass
class _FusedInputs:
    """Verified parent expressions and sampled initializers for one replay walk."""

    initializers: Mapping[Any, Any]
    expressions: dict[str, Any] = field(default_factory=dict)


class _ObservedValues(dict[int, Any]):
    """Realized tensors together with the deterministic initializer expressions."""

    def __init__(self, values: Mapping[int, Any], initializers: Mapping[Any, Any]) -> None:
        super().__init__(values)
        self._initializers = initializers


def _pin_draws(plan: Any, sources: Sequence[Any]) -> dict[Any, dict[Any, Any]] | None:
    """Hold the already required uniform-draw buffer across the single realization."""
    from tinygrad import Tensor

    if any(node.op.name in RNG_UOP_NAMES for root in sources for node in root.toposort()):
        return None  # A lazy input must share realization with its consumers.
    draws = {}
    for root in plan.recorded:
        if id(root) not in plan.random_values:
            continue
        has_rng: dict[Any, bool] = {}
        cuts = {}
        for node in root.toposort():
            has_rng[node] = node.op.name in RNG_UOP_NAMES or any(has_rng[s] for s in node.src)
            if has_rng[node] and node.op.name == "CONTIGUOUS":
                cuts[node] = Tensor(node)
                has_rng[node] = False
        if has_rng[root]:
            return None  # No existing buffer separates this draw from its consumer.
        draws[root] = cuts
    return draws


def _resolved_draws(draws: Mapping[Any, Mapping[Any, Any]]) -> dict[Any, Any]:
    """Keep only deterministic initializers after tinygrad binds the sampled buffers."""
    result = {}
    for root, cuts in draws.items():
        expression = root.substitute({node: tensor.uop for node, tensor in cuts.items()})
        if not any(node.op.name in RNG_UOP_NAMES for node in expression.toposort()):
            result[root] = expression
    return result


def _eager_observations(
    nodes: Sequence[Any],
    outputs: Sequence[Any],
    draws: Mapping[Any, Mapping[Any, Any]],
    extra: Sequence[Any],
) -> _ObservedValues:
    """Run the eager output kernels, then independent observers in the same native program.

    Planning the return first assigns buffers to the existing random draws without
    executing them. Observers read those buffers after the forward, so asking for a
    weight or a product cannot split a fused multiply-add in the returned value.
    Each observer is planned alone, just as an eager read of that UOp would be.
    """
    from tinygrad import Tensor
    from tinygrad.callify import transform_to_call
    from tinygrad.tensor import create_linear_with_vars
    from tinygrad.uop.ops import UOp

    realized = {id(tensor.uop): tensor for tensor in outputs}
    linear, variables = Tensor.linear_with_vars(*outputs)
    kernels = list(linear.src)
    samples = {node: tensor.uop for group in draws.values() for node, tensor in group.items()}
    for node in nodes:
        if id(node) in realized:
            continue
        value = node.substitute(samples) if samples else node
        call, buffers = transform_to_call(UOp.sink(value))
        observer, bindings = create_linear_with_vars(call)
        kernels.extend(observer.src)
        variables.update(bindings)
        realized[id(node)] = Tensor(value.substitute(buffers))
    if extra:
        backward, bindings = Tensor.linear_with_vars(*extra)
        kernels.extend(backward.src)
        variables.update(bindings)
    from tinygrad.engine.realize import run_linear

    run_linear(linear.replace(src=tuple(kernels)), variables)
    return _ObservedValues(realized, _resolved_draws(draws))


@contextmanager
def _observe_forward(
    plan: Any, sources: Sequence[Any], outputs: Sequence[Any]
) -> Iterator[list[_ObservedValues]]:
    """Plan observations after the capture has supplied all gradient targets."""
    result: list[_ObservedValues] = []
    if plan.edit_sites or not any(node.op.name == "REDUCE" for node in plan.recorded):
        yield result
        return
    draws = _pin_draws(plan, sources)
    if draws is None:
        yield result
        return
    nodes = tuple(dict.fromkeys((*sources, *plan.recorded)))

    def execute(values: Sequence[Any]) -> None:
        """Run the observed forward and any gradients supplied to the realization hook."""
        extra = values[len(nodes) : len(values) - len(outputs)]
        result.append(_eager_observations(nodes, outputs, draws, extra))

    token = _realize_program.set(execute)
    try:
        yield result
    finally:
        _realize_program.reset(token)


def _source_matches_payload(source_uop: Any, value: Any) -> bool:
    """Return whether a UOp source can be replaced by a saved tensor payload.

    Parameters
    ----------
    source_uop
        Original UOp source.
    value
        Saved tinygrad tensor payload.

    Returns
    -------
    bool
        True when dtype and shape match the saved payload.
    """

    try:
        from tinygrad import Tensor

        if _uop_name(source_uop) in {"CONST", "STACK"}:
            return False
        source_tensor = Tensor(source_uop)
    except Exception:
        return False
    return tuple(source_tensor.shape) == tuple(value.shape) and str(source_tensor.dtype) == str(
        value.dtype
    )


def _saved_single_output(
    op: Any,
    hidden_outputs_by_label: Mapping[str, Any] | None = None,
) -> Any:
    """Return one operation's saved payload, failing when it was dropped.

    Parameters
    ----------
    op
        Materialized TorchLens operation.
    hidden_outputs_by_label
        Runtime-only replay payloads keyed by raw op label.

    Returns
    -------
    Any
        Saved tinygrad tensor payload.
    """

    if (output := replay_payload(op, hidden_outputs_by_label or {})) is None:
        raise ValueError("tinygrad validation requires every replay payload to be saved.")
    return output


def _raw_parent_bindings(
    op: Any, ops_by_raw_label: Mapping[str, Any]
) -> tuple[dict[Any, Any], tuple[Any, ...]]:
    """Resolve bare and pass-qualified graph edges to capture-time labels."""
    final_to_raw = _final_to_raw_labels(ops_by_raw_label)
    arg_positions = record_member(op, "parent_arg_positions", {}).get("args", {})
    graph_positions = {
        position: (final_to_raw.get(label, label) if isinstance(label, str) else label)
        for position, label in arg_positions.items()
    }
    parent_labels = tuple(
        final_to_raw.get(label, label) if isinstance(label, str) else label
        for label in getattr(op, "parents", ())
    )
    return graph_positions, parent_labels


def _replay_observation(
    replay: Callable[..., Any],
    saved: Any,
    label: str,
    fused: _FusedInputs | None,
) -> tuple[Any, Any]:
    """Return the perturbation control and the exact capture-schedule replay."""
    isolated = replay()
    if fused is None:
        return saved, isolated
    expression = replay(fused=fused)
    fused.expressions[label] = expression.uop
    return isolated, expression.realize()
