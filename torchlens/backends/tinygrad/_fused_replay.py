"""Rebuild fused reduction expressions from the graph's recorded data inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..._utils._record_group_table import record_member
from .._validation_shared import replay_payload
from ._raw_labels import _final_to_raw_labels
from ._rules import RNG_UOP_NAMES
from ._uop_graph import _uop_name


def _pin_draws(plan: Any) -> dict[Any, dict[Any, Any]]:
    """Hold the already required uniform-draw buffer across the single realization."""
    from tinygrad import Tensor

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


def _replay_reductions(
    backend: Any,
    captures: Sequence[Any],
    ops: dict[str, Any],
    hidden: Mapping[str, Any],
    initializers: Mapping[Any, Any],
) -> dict[str, Any]:
    """Evaluate the full recorded DAG jointly so reductions can fuse as in capture."""
    from tinygrad import Tensor

    expressions: dict[str, Any] = {}
    values = {}
    outputs = {}
    for capture in captures:
        op = ops[capture.label_raw]
        value = backend._replay_uop_from_trace_graph(
            capture,
            op,
            ops,
            hidden_outputs_by_label=hidden,
            expressions=expressions,
            initializers=initializers,
        )
        expressions[capture.label_raw] = value.uop
        values[capture.label_raw] = Tensor(value.uop.contiguous())
        if op.graph.is_output_parent:
            outputs[capture.label_raw] = value
    if outputs:
        first, *rest = outputs.values()
        first.callify(*rest)
        values.update(outputs)
    Tensor.realize(*values.values())
    return values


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
