"""Coordinate grids for reads of aliases relabeled by scalar pointwise writes."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ._errors import ReceptiveFieldError

if TYPE_CHECKING:
    from .._data_classes.op import Op
    from ._types import ReceptiveField


_MISSING_COORDINATES = "Slice coordinates for a relabeled view-write alias were not saved."


class _AliasCoordinatesUnavailableError(ReceptiveFieldError):
    """A portable trace cannot reconstruct the index of a relabeled view."""


def _check_saved_coordinates(descriptor: ReceptiveField) -> None:
    """Identify this particular loss when a query needs the unavailable axes."""
    if descriptor.axes is None and any(
        note.endswith(_MISSING_COORDINATES) for note in descriptor.notes
    ):
        raise _AliasCoordinatesUnavailableError(_MISSING_COORDINATES)


def _coordinate_parents(op: Op) -> tuple[str, ...]:
    """Return the operand's own coordinate grid for a proven pointwise alias write."""
    parents = op.parents
    if len(parents) == 1:
        for edge in getattr(op, "edge_uses", ()):
            origin = getattr(edge, "_coordinate_parent", None)
            if isinstance(origin, str):
                return (origin,)
    return parents


def _grid_parents(op: Op, by_reference: Mapping[str, Op]) -> tuple[Op, ...]:
    """Resolve the concrete operations that supplied this read's coordinate grids."""
    return tuple(by_reference[label] for label in _coordinate_parents(op) if label in by_reference)


def _topological_operations(
    operations: tuple[Op, ...], by_reference: Mapping[str, Op], *, coordinate_grids: bool = False
) -> tuple[Op, ...]:
    """Return stable forward topological order, appending disconnected components."""

    order = {op.label: index for index, op in enumerate(operations)}
    parents = {
        op.label: _coordinate_parents(op) if coordinate_grids else op.parents for op in operations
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
