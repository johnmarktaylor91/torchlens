"""Coordinate grids for reads of aliases relabeled by scalar pointwise writes."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ._errors import ReceptiveFieldError

if TYPE_CHECKING:
    from .._data_classes.op import Op
    from ._types import ReceptiveField


_MISSING_COORDINATES = "Slice coordinates for a relabeled view-write alias were not saved."


class _AliasCoordinatesUnavailableError(ReceptiveFieldError):
    """A portable trace cannot reconstruct the index of a relabeled view."""


_OPAQUE_SLICE = "getitem slice coordinates were not saved"


def _geometry_error(descriptor: ReceptiveField, message: str) -> ReceptiveFieldError:
    """Identify this particular loss when a query needs the unavailable axes."""
    if (
        descriptor.axes is None
        and _MISSING_COORDINATES in descriptor.notes
        and any(note.endswith(_OPAQUE_SLICE) for note in descriptor.notes)
    ):
        return _AliasCoordinatesUnavailableError(_MISSING_COORDINATES)
    return ReceptiveFieldError(message)


def _coordinate_parents(op: Op) -> tuple[str, ...]:
    """Return the operand's own coordinate grid for a proven pointwise alias write."""
    parents = op.parents
    if len(parents) == 1:
        for edge in getattr(op, "edge_uses", ()):
            origin = getattr(edge, "_coordinate_parent", None)
            if isinstance(origin, str) and edge.parent_label == parents[0]:
                return (origin,)
    return parents


def _grid_parents(
    op: Op,
    by_reference: Mapping[str, Op],
    states: Mapping[str, Any],
    overrides: dict[str, tuple[str, ...]],
    model_inputs: bool,
) -> tuple[Op, ...]:
    """Use the operand grid when it carries the requested source's geometry.

    An interior source may be the writer itself, downstream of the original
    operand. Retain the mutation path for that query.
    """
    labels = op.parents
    grid = _coordinate_parents(op)
    if (
        grid != labels
        and grid[0] in by_reference
        and (model_inputs or states.get(by_reference[grid[0]].label))
    ):
        labels = overrides[op.label] = grid
    return tuple(by_reference[label] for label in labels if label in by_reference)


def _topological_operations(
    operations: tuple[Op, ...], by_reference: Mapping[str, Op], *, coordinate_grids: bool = False
) -> tuple[Op, ...]:
    """Return stable forward topological order, appending disconnected components."""

    order = {op.label: index for index, op in enumerate(operations)}
    parents = {
        op.label: tuple(dict.fromkeys((*op.parents, *_coordinate_parents(op))))
        if coordinate_grids
        else op.parents
        for op in operations
    }
    indegree = {
        label: sum(parent in by_reference for parent in labels) for label, labels in parents.items()
    }
    children: dict[str, list[str]] = defaultdict(list)
    for op in operations:
        for parent in parents[op.label]:
            if parent in by_reference:
                children[by_reference[parent].label].append(op.label)
    queue = deque(op.label for op in operations if indegree[op.label] == 0)
    result: list[Op] = []
    while queue:
        label = queue.popleft()
        result.append(by_reference[label])
        for child in sorted(children[label], key=order.__getitem__):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    seen = {op.label for op in result}
    result.extend(op for op in operations if op.label not in seen)
    return tuple(result)


def _ancestor_labels(
    input_label: str,
    operations: tuple[Op, ...],
    by_reference: Mapping[str, Op],
    grid_parents: Mapping[str, tuple[str, ...]],
) -> frozenset[str]:
    """Return operations reachable forward from one requested model input."""
    children: dict[str, set[str]] = {item.label: set() for item in operations}
    for item in operations:
        for parent in grid_parents.get(item.label, item.parents):
            if parent in by_reference:
                children[by_reference[parent].label].add(item.label)
    reachable = {input_label}
    stack = [input_label]
    while stack:
        label = stack.pop()
        unseen = children.get(label, set()) - reachable
        reachable.update(unseen)
        stack.extend(unseen)
    return frozenset(reachable)
