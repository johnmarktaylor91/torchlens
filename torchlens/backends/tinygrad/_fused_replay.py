"""Rebuild fused reduction expressions from the graph's recorded data inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._rules import RNG_UOP_NAMES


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
    outputs = []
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
        if op.is_output:
            outputs.append(value)
    Tensor.realize(*values.values(), *outputs)
    return values
