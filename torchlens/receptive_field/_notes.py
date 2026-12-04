"""Structurally shared provenance notes for receptive-field directional solvers.

Both directional solvers propagate per-operation provenance notes across the DAG.
Storing flat tuples per state/descriptor retains ``O(N^2)`` tuple slots on deep
graphs and makes every linear append or common-prefix merge ``O(N)``.

This module represents note histories as an immutable singly linked chain of
non-empty string chunks (:class:`_NoteChain`) rooted at the shared singleton
``_EMPTY_NOTES``. Linear appends allocate one link sharing the existing prefix,
and merges find the shared prefix iteratively (without recursion) and append
only the deduplicated suffix. Public :class:`ReceptiveField` descriptors expose
``notes`` as an exact ``tuple[str, ...]`` on access via :class:`_NotesField`.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True, eq=False)
class _NoteChain:
    """Immutable, structurally shared sequence of provenance note strings."""

    parent: _NoteChain | None
    items: tuple[str, ...]
    depth: int
    length: int
    unique: bool

    def __len__(self) -> int:
        """Return total note count in ``O(1)``."""

        return self.length

    def __bool__(self) -> bool:
        """Return whether the chain carries at least one note."""

        return self.length > 0

    def __iter__(self) -> Iterator[str]:
        """Iterate over notes in provenance order."""

        return iter(self.to_tuple())

    def __contains__(self, item: object) -> bool:
        """Test membership iteratively without allocating a flat tuple."""

        if not isinstance(item, str):
            return False
        node: _NoteChain | None = self
        while node is not None and node.length > 0:
            if item in node.items:
                return True
            node = node.parent
        return False

    def __repr__(self) -> str:
        """Return a bounded non-recursive representation."""

        return f"_NoteChain(length={self.length}, depth={self.depth}, unique={self.unique})"

    def __copy__(self) -> _NoteChain:
        """Return ``self`` because note chains are deeply immutable."""

        return self

    def __deepcopy__(self, memo: dict[int, object]) -> _NoteChain:
        """Return ``self`` without recursing along the parent chain."""

        del memo
        return self

    def __reduce__(self) -> tuple[object, ...]:
        """Serialize iteratively as a flat tuple to avoid recursion on deep chains."""

        return (_restore_note_chain, (self.to_tuple(), self.unique))

    def to_tuple(self) -> tuple[str, ...]:
        """Materialize the exact provenance note tuple without recursion."""

        if self.length == 0:
            return ()
        if self.parent is None or self.parent.length == 0:
            return self.items
        chunks: list[tuple[str, ...]] = []
        node: _NoteChain | None = self
        while node is not None and node.length > 0:
            chunks.append(node.items)
            node = node.parent
        chunks.reverse()
        return tuple(note for chunk in chunks for note in chunk)


_EMPTY_NOTES = _NoteChain(parent=None, items=(), depth=0, length=0, unique=True)
_NoteSequence = _NoteChain | tuple[str, ...]
_MAX_TRACKER_CURSORS = 8


def _restore_note_chain(items: tuple[str, ...], unique: bool) -> _NoteChain:
    """Reconstruct a pickled :class:`_NoteChain` from its flat tuple."""

    if not items:
        return _EMPTY_NOTES
    return _NoteChain(
        parent=_EMPTY_NOTES,
        items=items,
        depth=1,
        length=len(items),
        unique=unique,
    )


def _items_are_unique(items: tuple[str, ...]) -> bool:
    """Return whether a small chunk contains no duplicate strings."""

    return len(items) <= 1 or len(set(items)) == len(items)


def _diff_chains(
    old: _NoteChain, new: _NoteChain
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    """Return chunks in ``old`` and ``new`` strictly below their lowest common ancestor."""

    removed: list[tuple[str, ...]] = []
    added: list[tuple[str, ...]] = []
    u, v = old, new
    while u.depth > v.depth and u.parent is not None:
        removed.append(u.items)
        u = u.parent
    while v.depth > u.depth and v.parent is not None:
        added.append(v.items)
        v = v.parent
    while u is not v and u.parent is not None and v.parent is not None:
        removed.append(u.items)
        added.append(v.items)
        u = u.parent
        v = v.parent
    return removed, added


class _NoteTracker:
    """Solve-scoped birth index and bounded LCA cursor for fast merge deduplication.

    Lives only for the duration of one solve inside ``_GeometryMemo`` and is
    never referenced by retained :class:`_NoteChain` nodes or descriptors.
    """

    __slots__ = ("seq", "first_birth", "node_birth", "_cursors")

    def __init__(self) -> None:
        """Initialize an empty solve-scoped note tracker."""

        self.seq: int = 0
        self.first_birth: dict[str, int] = {}
        self.node_birth: dict[_NoteChain, int] = {}
        self._cursors: dict[str, tuple[_NoteChain, set[str]]] = {}

    def register(self, node: _NoteChain, parent: _NoteChain) -> None:
        """Record creation order for a node whose entire prefix belongs to this solve."""

        self.seq += 1
        birth = self.seq
        if parent is _EMPTY_NOTES or parent in self.node_birth:
            self.node_birth[node] = birth
        for note in node.items:
            self.first_birth.setdefault(note, birth)

    def all_fresh(self, items: tuple[str, ...]) -> bool:
        """Return whether ``items`` has no duplicates and no note seen earlier in this solve."""

        if not _items_are_unique(items):
            return False
        return all(note not in self.first_birth for note in items)

    def definitely_absent_from(self, prefix: _NoteChain, note: str) -> bool:
        """Return ``True`` when creation order proves ``note`` cannot appear in ``prefix``."""

        if prefix.length == 0:
            return True
        prefix_birth = self.node_birth.get(prefix)
        if prefix_birth is None:
            return False
        birth = self.first_birth.get(note)
        return birth is None or birth > prefix_birth

    def prefix_notes(self, prefix: _NoteChain, cursor_key: str = "") -> set[str]:
        """Return the exact note set of a unique ``prefix`` via an incremental LCA cursor."""

        entry = self._cursors.get(cursor_key)
        if entry is None:
            if len(self._cursors) >= _MAX_TRACKER_CURSORS:
                self._cursors.pop(next(iter(self._cursors)))
            cursor_node: _NoteChain = _EMPTY_NOTES
            cursor_set: set[str] = set()
        else:
            cursor_node, cursor_set = entry
        if cursor_node is not prefix:
            removed, added = _diff_chains(cursor_node, prefix)
            for chunk in removed:
                cursor_set.difference_update(chunk)
            for chunk in added:
                cursor_set.update(chunk)
            self._cursors[cursor_key] = (prefix, cursor_set)
        return cursor_set


def _coerce_notes(notes: _NoteSequence) -> _NoteChain:
    """Normalize a plain tuple or shared chain into a :class:`_NoteChain`."""

    if isinstance(notes, _NoteChain):
        return notes
    if not notes:
        return _EMPTY_NOTES
    return _NoteChain(
        parent=_EMPTY_NOTES,
        items=notes,
        depth=1,
        length=len(notes),
        unique=_items_are_unique(notes),
    )


def _append_notes(
    notes: _NoteSequence,
    items: tuple[str, ...],
    tracker: _NoteTracker | None = None,
) -> _NoteChain:
    """Append ``items`` to ``notes`` in ``O(len(items))`` time and space without deduplicating."""

    chain = _coerce_notes(notes)
    if not items:
        return chain
    if chain.length == 0:
        unique = _items_are_unique(items)
    elif chain.unique and tracker is not None and chain in tracker.node_birth:
        unique = tracker.all_fresh(items)
    else:
        unique = False
    node = _NoteChain(
        parent=chain,
        items=items,
        depth=chain.depth + 1,
        length=chain.length + len(items),
        unique=unique,
    )
    if tracker is not None:
        tracker.register(node, chain)
    return node


def _append_note(
    notes: _NoteSequence,
    note: str,
    tracker: _NoteTracker | None = None,
) -> _NoteChain:
    """Append one provenance note string to ``notes`` in ``O(1)`` time and space."""

    return _append_notes(notes, (note,), tracker)


def _deepest_unique_prefix(chain: _NoteChain) -> tuple[_NoteChain, list[tuple[str, ...]]]:
    """Split ``chain`` into its deepest known-unique prefix and trailing chunks."""

    chunks: list[tuple[str, ...]] = []
    node = chain
    while not node.unique and node.parent is not None:
        chunks.append(node.items)
        node = node.parent
    chunks.reverse()
    return node, chunks


def _branch_suffix_after_lca(
    first: _NoteChain,
    other: _NoteChain,
    covered: set[_NoteChain] | None,
) -> tuple[_NoteChain, list[tuple[str, ...]]]:
    """Return ``(stop_node, suffix_chunks)`` of ``other`` not already in ``first`` or ``covered``."""

    u, v = first, other
    while u.depth > v.depth and u.parent is not None:
        u = u.parent
    chunks: list[tuple[str, ...]] = []
    while v is not u and v.parent is not None:
        if covered is not None and v in covered:
            break
        chunks.append(v.items)
        if covered is not None:
            covered.add(v)
        if v.depth == u.depth and u.parent is not None:
            u = u.parent
        v = v.parent
    chunks.reverse()
    return v, chunks


def _notes_present_in_chain(prefix: _NoteChain, probes: set[str]) -> set[str]:
    """Return the subset of ``probes`` that appear anywhere in ``prefix`` (iterative)."""

    found: set[str] = set()
    remaining = set(probes)
    node: _NoteChain | None = prefix
    while node is not None and node.length > 0 and remaining:
        for note in node.items:
            if note in remaining:
                remaining.remove(note)
                found.add(note)
        node = node.parent
    return found


def _filter_against_prefix(
    prefix: _NoteChain,
    candidate_chunks: list[tuple[str, ...]],
    tracker: _NoteTracker | None,
    cursor_key: str,
) -> list[str]:
    """Deduplicate ``candidate_chunks`` in stable order while excluding notes in ``prefix``."""

    kept: list[str] = []
    seen_suffix: set[str] = set()
    need_prefix_check: list[str] = []
    for chunk in candidate_chunks:
        for note in chunk:
            if note in seen_suffix:
                continue
            seen_suffix.add(note)
            if prefix.length > 0 and (
                tracker is None or not tracker.definitely_absent_from(prefix, note)
            ):
                need_prefix_check.append(note)
            kept.append(note)
    if not need_prefix_check:
        return kept
    if tracker is not None:
        prefix_set = tracker.prefix_notes(prefix, cursor_key)
        in_prefix = {note for note in need_prefix_check if note in prefix_set}
    else:
        in_prefix = _notes_present_in_chain(prefix, set(need_prefix_check))
    if not in_prefix:
        return kept
    return [note for note in kept if note not in in_prefix]


def _nonempty_groups(groups: tuple[_NoteSequence, ...]) -> list[_NoteSequence]:
    """Drop empty groups and duplicate :class:`_NoteChain` identities in order."""

    result: list[_NoteSequence] = []
    seen_chain_ids: set[int] = set()
    for group in groups:
        if isinstance(group, _NoteChain):
            if group.length == 0 or id(group) in seen_chain_ids:
                continue
            seen_chain_ids.add(id(group))
            result.append(group)
        elif group:
            result.append(group)
    return result


def _collect_chain_merge_candidates(
    first: _NoteChain,
    rest: list[_NoteSequence],
) -> tuple[_NoteChain | None, _NoteChain, list[tuple[str, ...]]]:
    """Return ``(shortcut_result, unique_prefix, candidate_chunks)`` for a chain-led merge."""

    prefix, candidate_chunks = _deepest_unique_prefix(first)
    covered: set[_NoteChain] | None = set() if len(rest) > 1 else None
    for other in rest:
        if isinstance(other, _NoteChain):
            stop, suffix_chunks = _branch_suffix_after_lca(first, other, covered)
            if len(rest) == 1 and stop is first and other.unique:
                return other, prefix, candidate_chunks
            candidate_chunks.extend(suffix_chunks)
        else:
            candidate_chunks.append(other)
    return None, prefix, candidate_chunks


def _unique_notes(
    *groups: _NoteSequence,
    tracker: _NoteTracker | None = None,
    cursor_key: str = "",
) -> _NoteChain:
    """Combine provenance notes in stable order without duplicates while sharing prefixes."""

    non_empty = _nonempty_groups(groups)
    if not non_empty:
        return _EMPTY_NOTES

    first = non_empty[0]
    if isinstance(first, _NoteChain):
        if len(non_empty) == 1 and first.unique:
            return first
        shortcut, prefix, candidate_chunks = _collect_chain_merge_candidates(first, non_empty[1:])
        if shortcut is not None:
            return shortcut
    else:
        prefix = _EMPTY_NOTES
        candidate_chunks = [
            group.to_tuple() if isinstance(group, _NoteChain) else group for group in non_empty
        ]

    kept = _filter_against_prefix(prefix, candidate_chunks, tracker, cursor_key)
    if not kept:
        return prefix
    items = tuple(kept)
    node = _NoteChain(
        parent=prefix,
        items=items,
        depth=prefix.depth + 1,
        length=prefix.length + len(items),
        unique=True,
    )
    if tracker is not None:
        tracker.register(node, prefix)
    return node


class _NotesField:
    """Data descriptor exposing ``ReceptiveField.notes`` as an exact ``tuple[str, ...]``."""

    def __get__(self, instance: object | None, owner: type[object]) -> Any:
        """Materialize a stored :class:`_NoteChain` on read, or return a plain tuple."""

        del owner
        if instance is None:
            return self
        raw = instance.__dict__.get("notes", ())
        return raw.to_tuple() if isinstance(raw, _NoteChain) else raw

    def __set__(self, instance: object, value: Any) -> None:
        """Store a note tuple or shared chain during dataclass initialization or unpickling."""

        instance.__dict__["notes"] = value


def _descriptor_getstate(instance: object) -> dict[str, object]:
    """Serialize a descriptor with materialized ``tuple[str, ...]`` notes."""

    state = dict(instance.__dict__)
    raw = state.get("notes")
    if isinstance(raw, _NoteChain):
        state["notes"] = raw.to_tuple()
    return state


def _copy_descriptor(instance: Any) -> Any:
    """Return a shallow copy of a descriptor preserving shared note-chain storage."""

    copied = object.__new__(type(instance))
    for name, value in instance.__dict__.items():
        object.__setattr__(copied, name, value)
    return copied


def _deepcopy_descriptor(instance: Any, memo: dict[int, object]) -> Any:
    """Return a deep copy of a descriptor without recursing on deep note chains."""

    copied = object.__new__(type(instance))
    memo[id(instance)] = copied
    for name, value in instance.__dict__.items():
        if name == "notes" and isinstance(value, _NoteChain):
            object.__setattr__(copied, name, value)
        else:
            object.__setattr__(copied, name, copy.deepcopy(value, memo))
    return copied


__all__: tuple[str, ...] = ()
