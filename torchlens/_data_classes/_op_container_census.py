"""Alias census and streaming row visits for container-cell pooling.

Container pooling may replace a mutable container cell with a shared pooled
cell only when no other swept cell reaches the same container object;
replacing an aliased appearance would break the alias for later in-place
mutation. :func:`_census_container_cells` identifies mutable containers reached more than once. Subsequent
passes visit eligible cells in store order and retain only distinct content keys. Standard library only.
"""

from __future__ import annotations

import operator
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import Any


def _count_container_ids(
    value: Any,
    id_counts: dict[int, int],
    expanded_ids: set[int],
    depth: int,
) -> None:
    """Count every exact builtin MUTABLE container id reachable from one cell.

    The alias census behind the pooling guard: a container whose id is seen
    more than once across ALL swept cells is aliased in-store, and replacing
    any of its cell appearances would break the alias for later in-place
    mutation, so such cells never pool.

    Only ``dict``/``defaultdict``/``list``/``set`` ids matter (the pool key
    visits exactly those). Hashability bounds the walk: dict KEYS and
    ``set``/``frozenset`` members must be hashable, so no exact builtin
    mutable container can hide below them — dict values, list members, and
    tuple members are the only recursion edges.
    """

    cls = value.__class__
    if cls is dict or cls is defaultdict or cls is list:
        oid = id(value)
        id_counts[oid] = id_counts.get(oid, 0) + 1
        if depth >= 6 or oid in expanded_ids:
            return
        expanded_ids.add(oid)
        members = value if cls is list else value.values()
    elif cls is set:
        oid = id(value)
        id_counts[oid] = id_counts.get(oid, 0) + 1
        return
    elif cls is tuple and depth < 6 and id(value) not in expanded_ids:
        expanded_ids.add(id(value))
        members = value
    else:
        return
    # Recurse only into members this function acts on (an identity test on the
    # class, as above); every other member would return at once.
    walked = _WALKED_CLASS_IDS
    for member in members:
        if id(member.__class__) in walked:
            _count_container_ids(member, id_counts, expanded_ids, depth + 1)


#: ``id`` of each class ``_count_container_ids`` counts or expands.
_WALKED_CLASS_IDS = frozenset(map(id, (dict, defaultdict, list, set, tuple)))


#: Cell classes the pooling sweep acts on (everything else is skipped).
_SWEEP_CELL_CLASSES = frozenset({tuple, dict, list, set, defaultdict})
_GET_CLASS = operator.attrgetter("__class__")


def _sweep_columns(rows: list[list[Any]], scan_classes: frozenset[type], get_class: Any) -> Any:
    """Return the field ids whose column holds at least one swept-class cell.

    A ``__class__`` that is not hashable (only a pathological proxy can
    report one) cannot be tested against the set; every column is swept then.
    """

    try:
        return [
            fid
            for fid, column in enumerate(zip(*rows, strict=False))
            if not scan_classes.isdisjoint(map(get_class, column))
        ]
    except TypeError:
        return range(len(rows[0])) if rows else ()


#: ``_container_pool_key`` of an empty exact ``list``/``dict``/``set``.
_EMPTY_CONTAINER_POOL_KEYS: dict[type, Any] = {
    list: ("l", ()),
    dict: ("d", ()),
    set: ("s", frozenset()),
}


def _census_container_cells(stores: list[tuple[Any, Any]]) -> set[int]:
    """Find mutable objects reached more than once anywhere in the building stores."""

    id_counts: dict[int, int] = {}
    expanded_ids: set[int] = set()
    for store, _ in stores:
        rows = store.rows_building()
        if rows is None:
            continue
        sweep_fids = _sweep_columns(rows, _SWEEP_CELL_CLASSES, _GET_CLASS)
        for row in rows:
            for fid in sweep_fids:
                value = row[fid]
                cls = value.__class__
                if cls is tuple:
                    if value:
                        _count_container_ids(value, id_counts, expanded_ids, 0)
                elif cls is dict or cls is list or cls is set or cls is defaultdict:
                    if value or cls is defaultdict:
                        _count_container_ids(value, id_counts, expanded_ids, 0)
                    else:
                        oid = id(value)
                        id_counts[oid] = id_counts.get(oid, 0) + 1
    return {oid for oid, count in id_counts.items() if count > 1}


def _container_rows(stores: list[tuple[Any, Any]]) -> Iterator[tuple[Any, int, list[Any], Any]]:
    """Yield each building row and its eligible columns once per walk."""

    for store, fids in stores:
        rows = store.rows_building()
        if not rows:
            continue
        indices = (
            _sweep_columns(rows, _SWEEP_CELL_CLASSES, _GET_CLASS)
            if fids is None
            else [fid for fid in range(len(rows[0])) if fid in fids]
        )
        kind_store = store if fids is None else None
        for row_idx, row in enumerate(rows):
            yield kind_store, row_idx, row, indices


def _pool_occurrence_buckets(
    stores: list[tuple[Any, Any]], aliases: set[int], encode: Callable[..., Any]
) -> list[list[Any] | None]:
    """Record each nonempty cell's shared content key and final occurrence count."""

    # Only nonempty keys need an occurrence count. Cells themselves stay in
    # their stores throughout both walks, avoiding graph-sized lists of sites.
    occurrences: list[list[Any] | None] = []
    buckets: dict[Any, list[Any]] = {}
    for _, _, row, indices in _container_rows(stores):
        for fid in indices:
            value = row[fid]
            cls = value.__class__
            if cls is defaultdict or ((cls is list or cls is set or cls is dict) and value):
                key = _unaliased_pool_key(value, aliases, encode)
                bucket = None
                if key is not None:
                    bucket = buckets.get(key)
                    if bucket is None:
                        bucket = buckets[key] = [key, 0]
                    bucket[1] += 1
                occurrences.append(bucket)
    return occurrences


def _unaliased_pool_key(value: Any, aliases: set[int], encode: Callable[..., Any]) -> Any:
    """Return a content key only when replacing this cell preserves every alias."""

    if id(value) in aliases:
        return None
    visited_ids: list[int] = []
    key = encode(value, 0, visited_ids)
    return key if aliases.isdisjoint(visited_ids) else None
