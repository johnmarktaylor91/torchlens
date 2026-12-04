"""Regression tests for structurally shared receptive-field provenance notes.

Both directional solvers retain provenance notes across every solved state and
descriptor. Storing eager flat tuples retains ``O(N^2)`` tuple slots on deep
graphs. These tests pin:

* exact equivalence between :class:`_NoteChain` (tracked and standalone) and
  independent eager tuple semantics, including duplicates, shared prefixes,
  ancestor merges, repeated notes across prefixes, and branch-order stability;
* non-recursive behavior and a deterministic linear storage bound on deep
  chains well past Python's default recursion limit;
* linear retained storage and exact eager note equivalence across both
  receptive and projective directional solvers on real PyTorch DAGs;
* public ``ReceptiveField.notes`` tuple contract across native APIs,
  ``dataclasses.replace``, ``dataclasses.asdict`` / ``astuple``, ``copy``,
  ``copy.deepcopy``, equality/hashing, ``pickle``, immutability, and
  ``Trace.receptive_fields()`` / ``Trace.projective_fields()``.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
import random
import sys
from collections.abc import Iterable

import pytest
import torch
from torch import nn

import torchlens as tl
from torchlens.receptive_field import (
    ReceptiveField,
    ReceptiveFieldDirection,
    _engine,
    _engine_forward,
)
from torchlens.receptive_field._alias_geometry import _topological_operations
from torchlens.receptive_field._notes import (
    _EMPTY_NOTES,
    _append_note,
    _append_notes,
    _NoteChain,
    _NoteTracker,
    _unique_notes,
)
from torchlens.receptive_field._validation import check_geometric_metadata_invariants


def _eager_unique(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Independent reference implementation of stable join deduplication."""

    return tuple(dict.fromkeys(note for group in groups for note in group))


def _retained_note_slots(raw_notes: Iterable[object]) -> tuple[int, int]:
    """Return ``(distinct_nodes, retained_tuple_slots)`` without materializing chains."""

    seen_nodes: dict[int, _NoteChain] = {}
    seen_tuples: dict[int, tuple[object, ...]] = {}
    for raw in raw_notes:
        if isinstance(raw, _NoteChain):
            node: _NoteChain | None = raw
            while node is not None and id(node) not in seen_nodes:
                seen_nodes[id(node)] = node
                node = node.parent
        elif isinstance(raw, tuple):
            seen_tuples[id(raw)] = raw
    chain_slots = sum(len(node.items) for node in seen_nodes.values())
    tuple_slots = sum(len(items) for items in seen_tuples.values())
    return len(seen_nodes), chain_slots + tuple_slots


def _solution_raw_notes(solution: object) -> list[object]:
    """Read internal note storage from every state and descriptor without materializing."""

    states = solution.states.values()  # type: ignore[attr-defined]
    descriptors = solution.descriptors.values()  # type: ignore[attr-defined]
    return [
        *(state.notes for state in states),
        *(descriptor.__dict__.get("notes", ()) for descriptor in descriptors),
    ]


class _BranchedChain(nn.Module):
    """Parameterless branched residual chain exercising shared-prefix merges."""

    def __init__(self, blocks: int) -> None:
        super().__init__()
        self.blocks = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(self.blocks):
            left = torch.relu(torch.tanh(x))
            right = torch.sigmoid(x) if index % 3 == 0 else x
            x = left + right
        return x


class _MisalignedTwoAxisMerge(nn.Module):
    """Two-axis misaligned merge followed by a downstream join."""

    def __init__(self) -> None:
        super().__init__()
        self.branch_a = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.branch_b = nn.Conv2d(1, 1, kernel_size=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.branch_a(x)
        b = self.branch_b(x)[:, :, :-1, :-1]
        merged = a + b
        return merged + torch.relu(merged)


def _independent_eager_receptive_notes(trace: tl.Trace) -> dict[str, tuple[str, ...]]:
    """Compute receptive provenance notes eagerly for a simple data-only DAG."""

    operations = tuple(op for op in trace._layer_list if _engine._operation_is_live(op))
    by_ref = {
        ref: op for op in operations for ref in (op.label, op.layer_label, op._layer_label_raw)
    }
    eager: dict[str, tuple[str, ...]] = {}
    for op in _topological_operations(operations, by_ref, coordinate_grids=True):
        if op.is_input:
            eager[op.label] = ()
            continue
        result, _ = _engine._rule_result(op)
        local = (f"{op.label}: {result.note}",) if result.note else ()
        branches = [
            eager[by_ref[parent].label] + local
            for parent in op.parents
            if parent in by_ref and by_ref[parent].label in eager
        ]
        if len(branches) == 1:
            eager[op.label] = branches[0]
        elif branches:
            eager[op.label] = _eager_unique(*branches)
    return eager


def _independent_eager_projective_notes(trace: tl.Trace) -> dict[str, tuple[str, ...]]:
    """Compute projective provenance notes eagerly for a simple single-output DAG."""

    operations = tuple(op for op in trace._layer_list if _engine._operation_is_live(op))
    by_ref = {
        ref: op for op in operations for ref in (op.label, op.layer_label, op._layer_label_raw)
    }
    targets = {op.label for op in trace.output_ops}
    eager: dict[str, tuple[str, ...]] = {}
    for op in reversed(_topological_operations(operations, by_ref)):
        branches: list[tuple[str, ...]] = []
        if op.label in targets:
            branches.append(())
        for ref in op.children:
            if ref not in by_ref:
                continue
            child = by_ref[ref]
            if child.label not in eager:
                continue
            result, _ = _engine._rule_result(child)
            local = (f"{child.label}: {result.note}",) if result.note else ()
            branches.append(eager[child.label] + local)
        if len(branches) == 1:
            eager[op.label] = branches[0]
        elif branches:
            eager[op.label] = _eager_unique(*branches)
    return eager


@pytest.mark.parametrize("use_tracker", [True, False])
def test_note_chain_matches_independent_eager_semantics_with_shared_paths_and_branch_order(
    use_tracker: bool,
) -> None:
    """Shared chains match eager tuple concatenation and stable join deduplication."""

    tracker = _NoteTracker() if use_tracker else None
    prefix = _append_notes(_EMPTY_NOTES, ("p0", "p1"), tracker)
    # Linear append preserves duplicates verbatim.
    dup_branch = _append_notes(prefix, ("p0", "a", "a"), tracker)
    assert dup_branch.to_tuple() == ("p0", "p1", "p0", "a", "a")

    # Branch order at joins determines surviving order.
    left = _append_notes(prefix, ("x", "shared", "y"), tracker)
    right = _append_notes(prefix, ("z", "shared", "x"), tracker)
    assert _unique_notes(left, right, tracker=tracker, cursor_key="in").to_tuple() == (
        "p0",
        "p1",
        "x",
        "shared",
        "y",
        "z",
    )
    assert _unique_notes(right, left, tracker=tracker, cursor_key="in").to_tuple() == (
        "p0",
        "p1",
        "z",
        "shared",
        "x",
        "y",
    )

    # Ancestor joins work in both branch orders.
    assert _unique_notes(prefix, left, tracker=tracker, cursor_key="in").to_tuple() == (
        "p0",
        "p1",
        "x",
        "shared",
        "y",
    )
    assert _unique_notes(left, prefix, tracker=tracker, cursor_key="in").to_tuple() == (
        "p0",
        "p1",
        "x",
        "shared",
        "y",
    )
    # Plain-tuple join (as in scalar/control-neutral merges) deduplicates cleanly.
    neutral = _unique_notes(dup_branch, ("p1", "neutral"), tracker=tracker, cursor_key="in")
    assert neutral.to_tuple() == ("p0", "p1", "a", "neutral")

    # Randomized DAG equivalence against independent eager tuple semantics.
    rng = random.Random(1203 if use_tracker else 1204)
    chains: list[_NoteChain] = [_EMPTY_NOTES]
    eagers: list[tuple[str, ...]] = [()]
    shared_pool = ("dup_0", "dup_1", "dup_2", "dup_3", "dup_4", "dup_5")
    for step in range(300):
        kind = rng.choice(("append", "extend", "merge2", "merge_many", "merge_tuple", "merge_self"))
        if kind == "append":
            idx = rng.randrange(len(chains))
            note = f"u_{step}" if rng.random() < 0.6 else rng.choice(shared_pool)
            chains.append(_append_note(chains[idx], note, tracker))
            eagers.append(eagers[idx] + (note,))
        elif kind == "extend":
            idx = rng.randrange(len(chains))
            items = tuple(
                f"e_{step}_{j}" if rng.random() < 0.5 else rng.choice(shared_pool)
                for j in range(rng.randint(0, 3))
            )
            chains.append(_append_notes(chains[idx], items, tracker))
            eagers.append(eagers[idx] + items)
        elif kind == "merge2":
            i, j = rng.randrange(len(chains)), rng.randrange(len(chains))
            chains.append(_unique_notes(chains[i], chains[j], tracker=tracker, cursor_key="r"))
            eagers.append(_eager_unique(eagers[i], eagers[j]))
        elif kind == "merge_many":
            idxs = [rng.randrange(len(chains)) for _ in range(rng.randint(2, 5))]
            chains.append(
                _unique_notes(*(chains[i] for i in idxs), tracker=tracker, cursor_key="r")
            )
            eagers.append(_eager_unique(*(eagers[i] for i in idxs)))
        elif kind == "merge_tuple":
            idx = rng.randrange(len(chains))
            extra = (rng.choice(shared_pool), f"t_{step}")
            chains.append(_unique_notes(chains[idx], extra, tracker=tracker, cursor_key="r"))
            eagers.append(_eager_unique(eagers[idx], extra))
        else:
            idx = rng.randrange(len(chains))
            chains.append(_unique_notes(chains[idx], chains[idx], tracker=tracker, cursor_key="r"))
            eagers.append(_eager_unique(eagers[idx], eagers[idx]))
        assert chains[-1].to_tuple() == eagers[-1]
        assert len(chains[-1]) == len(eagers[-1])
        assert bool(chains[-1]) == bool(eagers[-1])


def test_note_chain_deep_linear_and_merge_chains_are_non_recursive_and_linear_space() -> None:
    """Chains past the recursion limit stay iterative and retain O(N) total slots."""

    blocks = max(sys.getrecursionlimit() + 500, 1500)
    tracker = _NoteTracker()
    current = _append_note(_EMPTY_NOTES, "global_repeat", tracker)
    retained: list[_NoteChain] = [current]
    for index in range(blocks):
        left = _append_notes(current, (f"left_{index}", "global_repeat"), tracker)
        right = _append_notes(current, ("global_repeat", f"right_{index}"), tracker)
        merged = _unique_notes(left, right, tracker=tracker, cursor_key="input.x")
        current = _append_notes(merged, (f"dup_{index}", f"dup_{index}"), tracker)
        retained.extend((left, right, merged, current))

    _, retained_slots = _retained_note_slots(retained)
    naive_flat_slots = sum(len(chain_item) for chain_item in retained)
    assert retained_slots <= 10 * blocks + 16
    assert retained_slots * 100 < naive_flat_slots

    flat = current.to_tuple()
    assert len(flat) == 3 * blocks + 2
    assert flat[0] == "global_repeat"
    assert flat[-2:] == (f"dup_{blocks - 1}", f"dup_{blocks - 1}")
    assert flat.count("global_repeat") == 1
    assert flat.count("dup_0") == 1
    assert "left_0" in current
    assert "missing_note" not in current
    assert "_NoteChain(" in repr(current)
    assert copy.copy(current) is current
    assert copy.deepcopy(current) is current
    assert pickle.loads(pickle.dumps(current)).to_tuple() == flat


def test_directional_solvers_retain_linear_note_storage_and_match_eager_semantics() -> None:
    """Both receptive and projective solvers match eager notes with linear retained storage."""

    torch.manual_seed(0)
    small_trace = tl.trace(_BranchedChain(blocks=40), torch.randn(1, 4))
    try:
        receptive_sol = _engine.solve(small_trace)
        projective_sol = _engine_forward.solve_projective(small_trace, small_trace.output_ops)
        expected_receptive = _independent_eager_receptive_notes(small_trace)
        expected_projective = _independent_eager_projective_notes(small_trace)

        assert len(receptive_sol.descriptors) == len(expected_receptive)
        for (op_label, _), descriptor in receptive_sol.descriptors.items():
            assert type(descriptor.notes) is tuple
            assert descriptor.notes == expected_receptive[op_label]

        assert len(projective_sol.descriptors) == len(expected_projective)
        for (op_label, _), descriptor in projective_sol.descriptors.items():
            assert type(descriptor.notes) is tuple
            assert descriptor.notes == expected_projective[op_label]

        assert check_geometric_metadata_invariants(small_trace) is True
    finally:
        small_trace.cleanup()

    # Deterministic space bound on a larger branched trace across both directions.
    large_trace = tl.trace(_BranchedChain(blocks=160), torch.randn(1, 4))
    try:
        receptive_large = _engine.solve(large_trace)
        projective_large = _engine_forward.solve_projective(large_trace, large_trace.output_ops)
        for solution in (receptive_large, projective_large):
            for descriptor in solution.descriptors.values():
                raw = descriptor.__dict__.get("notes", ())
                assert raw == () or isinstance(raw, _NoteChain)
            _, retained_slots = _retained_note_slots(_solution_raw_notes(solution))
            eager_slots = sum(len(d.notes) for d in solution.descriptors.values())
            assert retained_slots <= 4 * len(solution.descriptors)
            assert retained_slots * 25 < eager_slots
    finally:
        large_trace.cleanup()


def test_misaligned_merge_duplicates_preserved_locally_and_deduped_downstream() -> None:
    """Per-axis duplicate merge notes survive on the merge op and dedup at the next join."""

    torch.manual_seed(0)
    trace = tl.trace(_MisalignedTwoAxisMerge().eval(), torch.randn(1, 1, 8, 8))
    try:
        sol = _engine.solve(trace)
        add_descriptors = [
            descriptor for descriptor in sol.descriptors.values() if descriptor.rule == "add"
        ]
        assert len(add_descriptors) == 2
        first_merge, second_merge = add_descriptors

        misaligned_note = (
            f"{first_merge.op_label}: branch grids are misaligned; "
            "using a sound endpoint-chord envelope"
        )
        assert type(first_merge.notes) is tuple
        assert first_merge.notes.count(misaligned_note) == 2
        assert second_merge.notes.count(misaligned_note) == 1
        assert check_geometric_metadata_invariants(trace) is True
    finally:
        trace.cleanup()


def test_receptive_field_descriptor_native_apis_and_serialization() -> None:
    """Public ReceptiveField preserves tuple notes across dataclass, copy, equality, and pickle."""

    torch.manual_seed(0)
    trace = tl.trace(_BranchedChain(blocks=12), torch.randn(1, 4))
    try:
        receptive_desc = next(iter(trace.output_ops[0].receptive_field.per_input.values()))
        projective_desc = next(iter(trace.input_ops[0].projective_field.per_input.values()))

        for desc in (receptive_desc, projective_desc):
            expected_notes = desc.notes
            assert type(expected_notes) is tuple
            assert len(expected_notes) > 10
            assert isinstance(desc.__dict__["notes"], _NoteChain)

            # Manual construction with an explicit tuple compares and hashes identically.
            manual = ReceptiveField(
                op_label=desc.op_label,
                io_role=desc.io_role,
                input_op_label=desc.input_op_label,
                input_shape=desc.input_shape,
                axis_roles=desc.axis_roles,
                axes=desc.axes,
                status=desc.status,
                alignment=desc.alignment,
                batch_coupled=desc.batch_coupled,
                rule=desc.rule,
                notes=expected_notes,
                direction=desc.direction,
                unit_shape=desc.unit_shape,
            )
            assert desc == manual
            assert manual == desc
            assert hash(desc) == hash(manual)
            assert len({desc, manual}) == 1
            assert repr(desc) == repr(manual)

            # dataclasses.replace, asdict, astuple
            replaced_rule = dataclasses.replace(desc, rule="custom_rule")
            assert replaced_rule.rule == "custom_rule"
            assert replaced_rule.notes == expected_notes
            assert type(replaced_rule.notes) is tuple

            replaced_notes = dataclasses.replace(desc, notes=("only_note",))
            assert replaced_notes.notes == ("only_note",)
            assert replaced_notes != desc

            as_dict = dataclasses.asdict(desc)
            assert as_dict["notes"] == expected_notes
            assert type(as_dict["notes"]) is tuple
            as_tuple = dataclasses.astuple(desc)
            assert as_tuple[10] == expected_notes
            assert type(as_tuple[10]) is tuple

            # copy and deepcopy preserve structural sharing and exact equality.
            shallow = copy.copy(desc)
            deep = copy.deepcopy(desc)
            assert shallow == desc and deep == desc
            assert hash(shallow) == hash(desc) and hash(deep) == hash(desc)
            assert isinstance(shallow.__dict__["notes"], _NoteChain)
            assert isinstance(deep.__dict__["notes"], _NoteChain)
            assert shallow.notes == expected_notes and deep.notes == expected_notes

            # Pickle serializes plain tuple notes and round-trips identically.
            restored = pickle.loads(pickle.dumps(desc))
            assert restored == desc
            assert hash(restored) == hash(desc)
            assert type(restored.__dict__["notes"]) is tuple
            assert restored.notes == expected_notes

            # Frozen dataclass immutability stays enforced.
            with pytest.raises(dataclasses.FrozenInstanceError):
                desc.notes = ()  # type: ignore[misc]
            with pytest.raises(dataclasses.FrozenInstanceError):
                del desc.notes  # type: ignore[misc]

            # Structural pattern matching extracts the materialized tuple.
            match desc:
                case ReceptiveField(_, _, _, _, _, _, _, _, _, _, matched_notes):
                    assert type(matched_notes) is tuple
                    assert matched_notes == expected_notes
                case _:
                    raise AssertionError("ReceptiveField pattern match failed")

        # Verify direction values on both descriptors.
        assert receptive_desc.direction is ReceptiveFieldDirection.RECEPTIVE
        assert projective_desc.direction is ReceptiveFieldDirection.PROJECTIVE

        # Tabular profiles expose exact tuple notes when pandas is installed.
        pytest.importorskip("pandas")
        for profile in (trace.receptive_fields(), trace.projective_fields()):
            col = profile.to_pandas()["notes"].tolist()
            assert col and all(type(item) is tuple for item in col)
    finally:
        trace.cleanup()
