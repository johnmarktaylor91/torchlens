"""Regression tests for linear-time wide module hierarchy construction.

Wide models with many direct children under ``self`` or under a container module
previously hit quadratic list-membership scans in:

* ``torchlens._postprocess.labeling._build_module_hierarchy_dicts``
  (``top_level_modules`` and ``module_children`` deduplication),
* ``torchlens._postprocess._root_module_log._root_call_children``
  (``self:1`` call-child deduplication),
* ``torchlens._postprocess.finalization._build_submodule_call_logs``
  (top-level parent resolution against ``mbd["top_level_module_ops"]``), and
* ``torchlens._postprocess.finalization._resolve_call_hierarchy``
  (per-module child address deduplication).

These tests pin deterministic equality and iteration work bounds alongside
exact output identity, ordering, deduplication, address/pass distinctions,
pre-populated collection handling, default arguments, and real CPU captures
covering wide roots, bound-method explicit-``self`` roots, wide containers,
and repeated/shared modules.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Iterable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import torchlens as tl
from torchlens._postprocess._root_module_log import (
    _child_to_parent_pass_map,
    _root_call_children,
)
from torchlens._postprocess.finalization import (
    _build_submodule_call_logs,
    _resolve_call_hierarchy,
)
from torchlens._postprocess.labeling import _build_module_hierarchy_dicts
from torchlens.validation._invariants import check_metadata_invariants


class _WorkCounter:
    """Deterministic operation counter for equality, membership, and iteration work."""

    def __init__(self) -> None:
        self.eq_calls = 0
        self.contains_calls = 0
        self.contains_steps = 0
        self.iter_calls = 0
        self.iter_steps = 0


class _CountingStr(str):
    """String subclass that counts equality comparisons across ``rsplit`` results."""

    _counter: _WorkCounter

    def __new__(cls, value: str, counter: _WorkCounter) -> _CountingStr:
        obj = super().__new__(cls, value)
        obj._counter = counter
        return obj

    def __eq__(self, other: object) -> bool:
        self._counter.eq_calls += 1
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    def rsplit(self, sep: str | None = None, maxsplit: int = -1) -> list[str]:
        return [_CountingStr(part, self._counter) for part in super().rsplit(sep, maxsplit)]


class _CountingList(list[str]):
    """List subclass that counts linear ``in`` scans and full iterations."""

    def __init__(self, items: Iterable[str] = (), *, counter: _WorkCounter) -> None:
        super().__init__(items)
        self._counter = counter

    def __contains__(self, item: object) -> bool:
        self._counter.contains_calls += 1
        for elem in super().__iter__():
            self._counter.contains_steps += 1
            if elem == item:
                return True
        return False

    def __iter__(self) -> Iterator[str]:
        self._counter.iter_calls += 1
        for elem in super().__iter__():
            self._counter.iter_steps += 1
            yield elem


class _FakeTrace:
    """Minimal weakref-capable Trace stub for unit-testing postprocess helpers."""

    def __init__(self, mbd: dict[str, Any]) -> None:
        self._module_capture_ws = SimpleNamespace(
            module_build_data=mbd,
            module_forward_args={},
        )
        self._layer_list: list[Any] = []
        self.ops: dict[str, Any] = {}
        self._layer_dict_all_keys: dict[str, Any] = {}


def _fake_trace(mbd: dict[str, Any]) -> Any:
    """Construct a minimal weakref-capable Trace stub for postprocess helpers."""

    return _FakeTrace(mbd)


def _reference_hierarchy_dicts(mbd: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    """Independent reference matching original ``_build_module_hierarchy_dicts`` semantics."""

    top_level = list(mbd["top_level_modules"])
    for module in mbd["top_level_module_ops"]:
        module_no_pass = module.rsplit(":", 1)[0]
        if module_no_pass == "self":
            for child in mbd["module_pass_children"].get(module, ()):
                child_no_pass = child.rsplit(":", 1)[0]
                if child_no_pass not in top_level:
                    top_level.append(child_no_pass)
            continue
        if module_no_pass not in top_level:
            top_level.append(module_no_pass)

    module_children: dict[str, list[str]] = {k: list(v) for k, v in mbd["module_children"].items()}
    for module_parent, children in mbd["module_pass_children"].items():
        parent_addr = module_parent.rsplit(":", 1)[0]
        for module_child in children:
            child_addr = module_child.rsplit(":", 1)[0]
            if child_addr == parent_addr:
                continue
            bucket = module_children.setdefault(parent_addr, [])
            if child_addr not in bucket:
                bucket.append(child_addr)
    return top_level, module_children


def _reference_root_call_children(mbd: dict[str, Any]) -> list[str]:
    """Independent reference matching original ``_root_call_children`` semantics."""

    children: list[str] = []
    for label in mbd.get("top_level_module_ops", ()):
        if label.rsplit(":", 1)[0] != "self" and label not in children:
            children.append(label)
    for label in mbd.get("module_pass_children", {}).get("self:1", ()):
        if label != "self:1" and label not in children:
            children.append(label)
    return children


def _measure_hierarchy_dicts(width: int, *, explicit_self: bool) -> _WorkCounter:
    """Measure work of ``_build_module_hierarchy_dicts`` at a given width."""

    counter = _WorkCounter()
    if explicit_self:
        top_ops = _CountingList([_CountingStr("self:1", counter)], counter=counter)
        pass_children: dict[str, list[str]] = {
            _CountingStr("self:1", counter): _CountingList(
                [_CountingStr(f"layers.{i}:1", counter) for i in range(width)],
                counter=counter,
            )
        }
    else:
        top_ops = _CountingList(
            [_CountingStr(f"layers.{i}:1", counter) for i in range(width)],
            counter=counter,
        )
        pass_children = {
            _CountingStr("wide_parent:1", counter): _CountingList(
                [_CountingStr(f"wide_parent.child_{i}:1", counter) for i in range(width)],
                counter=counter,
            )
        }

    mbd: dict[str, Any] = {
        "top_level_module_ops": top_ops,
        "top_level_modules": _CountingList([], counter=counter),
        "module_pass_children": pass_children,
        "module_children": defaultdict(lambda: _CountingList([], counter=counter)),
    }
    expected_top, expected_children = _reference_hierarchy_dicts(
        {
            "top_level_module_ops": [str(x) for x in top_ops],
            "top_level_modules": [],
            "module_pass_children": {str(k): [str(x) for x in v] for k, v in pass_children.items()},
            "module_children": {},
        }
    )
    _build_module_hierarchy_dicts(_fake_trace(mbd))
    assert mbd["top_level_modules"] == expected_top
    assert dict(mbd["module_children"]) == expected_children
    return counter


@pytest.mark.parametrize("explicit_self", [False, True])
def test_build_module_hierarchy_dicts_linear_work_and_exact_semantics(
    explicit_self: bool,
) -> None:
    """``_build_module_hierarchy_dicts`` scales linearly and preserves identity and semantics."""

    small = _measure_hierarchy_dicts(150, explicit_self=explicit_self)
    large = _measure_hierarchy_dicts(600, explicit_self=explicit_self)

    assert small.contains_calls == 0
    assert small.contains_steps == 0
    assert large.contains_calls == 0
    assert large.contains_steps == 0
    assert large.eq_calls <= 4 * 600 + 16
    assert large.eq_calls / max(1, small.eq_calls) <= 5.0

    # Pre-populated collections, list identity, multi-pass parents, self-only parents,
    # explicit self expansion, and colon-bearing module addresses.
    pre_top = ["pre0", "y"]
    pre_p_children = ["pre_child", "c1"]
    mbd: dict[str, Any] = {
        "top_level_module_ops": ["x:1", "self:1", "y:1", "self:2", "x:2", "ns:mod:1"],
        "top_level_modules": pre_top,
        "module_pass_children": defaultdict(
            list,
            {
                "self:1": ["self:1", "self:2", "pre0:1", "a:1", "b:1", "a:2"],
                "self:2": ["b:2", "c:1"],
                "p:1": ["p:2", "p:3"],
                "p:2": ["pre_child:1", "c1:1", "c2:1"],
                "p:3": ["c2:2", "c3:1"],
                "self_only:1": ["self_only:2"],
                "empty_parent:1": [],
                "ns:mod:1": ["ns:mod:2", "leaf:1"],
            },
        ),
        "module_children": defaultdict(list, {"p": pre_p_children}),
    }
    expected_top, expected_children = _reference_hierarchy_dicts(copy.deepcopy(mbd))
    _build_module_hierarchy_dicts(_fake_trace(mbd))

    assert mbd["top_level_modules"] is pre_top
    assert mbd["module_children"]["p"] is pre_p_children
    assert mbd["top_level_modules"] == expected_top
    assert dict(mbd["module_children"]) == expected_children
    assert "self_only" not in mbd["module_children"]
    assert "empty_parent" not in mbd["module_children"]


def _measure_root_call_children(width: int, *, explicit_self: bool) -> _WorkCounter:
    """Measure work of ``_root_call_children`` at a given width."""

    counter = _WorkCounter()
    if explicit_self:
        mbd: dict[str, Any] = {
            "top_level_module_ops": _CountingList(
                [_CountingStr("self:1", counter)], counter=counter
            ),
            "module_pass_children": {
                "self:1": _CountingList(
                    [_CountingStr(f"layers.{i}:1", counter) for i in range(width)],
                    counter=counter,
                )
            },
        }
    else:
        mbd = {
            "top_level_module_ops": _CountingList(
                [_CountingStr(f"layers.{i}:1", counter) for i in range(width)],
                counter=counter,
            ),
            "module_pass_children": {},
        }
    result = _root_call_children(mbd)
    assert result == [f"layers.{i}:1" for i in range(width)]
    return counter


@pytest.mark.parametrize("explicit_self", [False, True])
def test_root_call_children_linear_work_and_exact_semantics(explicit_self: bool) -> None:
    """``_root_call_children`` scales linearly and preserves order, identity, and self rules."""

    small = _measure_root_call_children(150, explicit_self=explicit_self)
    large = _measure_root_call_children(600, explicit_self=explicit_self)

    assert large.eq_calls <= 2 * 600 + 16
    assert large.eq_calls / max(1, small.eq_calls) <= 5.0

    # Empty / missing-key default behavior.
    assert _root_call_children({}) == []

    # Exact address-vs-pass filter distinction and first-seen string object identity.
    x1_first = "x" + ":1"
    x1_dup = "".join(["x", ":1"])
    self2 = "self" + ":2"
    y1 = "y" + ":1"
    mixed_mbd = {
        "top_level_module_ops": ["self:1", "self:2", x1_first, x1_dup],
        "module_pass_children": {"self:1": ["self:1", self2, x1_dup, y1]},
    }
    expected = _reference_root_call_children(mixed_mbd)
    actual = _root_call_children(mixed_mbd)
    assert actual == expected == ["x:1", "self:2", "y:1"]
    assert actual[0] is x1_first
    assert actual[1] is self2
    assert actual[2] is y1


def _measure_submodule_call_logs(width: int, mode: str) -> _WorkCounter:
    """Measure ``_build_submodule_call_logs`` work in module-logs, unparented, or repeated modes."""

    counter = _WorkCounter()
    if mode == "repeated_defaults":
        top_ops = _CountingList(
            [_CountingStr(f"rep:{i}", counter) for i in range(1, width + 1)],
            counter=counter,
        )
        mbd: dict[str, Any] = {
            "top_level_module_ops": top_ops,
            "module_pass_layers": {},
            "module_pass_children": {},
            "module_layer_argnames": {},
        }
        ops, labels = _build_submodule_call_logs(_fake_trace(mbd), "rep", width, {}, mbd)
        assert labels == [f"rep:{i}" for i in range(1, width + 1)]
        assert all(call.call_parent == "self:1" for call in ops.values())
        return counter

    top_ops = _CountingList(
        [_CountingStr(f"layers.{i}:1", counter) for i in range(width)],
        counter=counter,
    )
    mbd = {
        "top_level_module_ops": top_ops,
        "module_pass_layers": {},
        "module_pass_children": {},
        "module_layer_argnames": {},
    }
    child_to_parent = _child_to_parent_pass_map(mbd)
    trace = _fake_trace(mbd)
    pass_dict: dict[str, Any] = {}
    prefix = "layers" if mode == "module_logs" else "orphan"
    expected_parent = "self:1" if mode == "module_logs" else None
    for i in range(width):
        ops, _ = _build_submodule_call_logs(
            trace,
            f"{prefix}.{i}",
            1,
            pass_dict,
            mbd,
            child_to_parent,
            _top_level_module_ops=frozenset(),
        )
        assert ops[1].call_parent == expected_parent
    return counter


@pytest.mark.parametrize("mode", ["module_logs", "unparented", "repeated_defaults"])
def test_build_submodule_call_logs_linear_parent_lookup_all_modes(mode: str) -> None:
    """Top-level parent resolution in ``_build_submodule_call_logs`` scales linearly."""

    small = _measure_submodule_call_logs(150, mode)
    large = _measure_submodule_call_logs(600, mode)

    assert small.contains_calls == 0
    assert small.contains_steps == 0
    assert large.contains_calls == 0
    assert large.contains_steps == 0
    assert small.iter_calls == 1
    assert small.iter_steps == 150
    assert large.iter_calls == 1
    assert large.iter_steps == 600
    assert large.eq_calls <= 2 * 600 + 16
    if small.eq_calls > 0:
        assert large.eq_calls / small.eq_calls <= 5.0


def test_build_submodule_call_logs_legacy_map_precedence_and_short_circuit() -> None:
    """Direct callers with legacy reverse maps preserve precedence, lazy indexing, and short-circuit."""

    counter = _WorkCounter()
    mbd: dict[str, Any] = {
        "top_level_module_ops": _CountingList(
            [_CountingStr(lbl, counter) for lbl in ("shared:1", "shared:3", "shared:4")],
            counter=counter,
        ),
        "module_pass_layers": {},
        "module_pass_children": {"box:1": ["shared:1", "shared:2"]},
        "module_layer_argnames": {},
    }
    # Legacy caller supplies only module_pass_children (without top-level defaults).
    legacy_c2p = {"shared:1": "box:1", "shared:2": "box:1"}
    ops, _ = _build_submodule_call_logs(_fake_trace(mbd), "shared", 5, {}, mbd, legacy_c2p)
    assert [ops[i].call_parent for i in range(1, 6)] == [
        "box:1",  # explicit parent wins over top_level_module_ops
        "box:1",
        "self:1",  # lazily indexed from top_level_module_ops
        "self:1",
        None,  # absent from both
    ]
    assert counter.contains_calls == 0
    assert counter.iter_calls == 1

    # When precomputed via _child_to_parent_pass_map, exact same precedence holds.
    folded_c2p = _child_to_parent_pass_map(mbd)
    ops_folded, _ = _build_submodule_call_logs(
        _fake_trace(mbd),
        "shared",
        5,
        {},
        mbd,
        folded_c2p,
        _top_level_module_ops=frozenset(),
    )
    assert [ops_folded[i].call_parent for i in range(1, 6)] == [
        "box:1",
        "box:1",
        "self:1",
        "self:1",
        None,
    ]

    # Short-circuit: absent top_level_module_ops key is untouched when all passes hit child_to_parent.
    mbd_without_top = {
        "module_pass_layers": {},
        "module_pass_children": {"p:1": ["c:1"]},
        "module_layer_argnames": {},
    }
    ops_sc, _ = _build_submodule_call_logs(
        _fake_trace(mbd_without_top), "c", 1, {}, mbd_without_top, {"c:1": "p:1"}
    )
    assert ops_sc[1].call_parent == "p:1"


def test_resolve_call_hierarchy_linear_work_and_exact_semantics() -> None:
    """``_resolve_call_hierarchy`` deduplicates wide child lists in linear time."""

    def measure(width: int) -> _WorkCounter:
        counter = _WorkCounter()
        children = _CountingList(
            [_CountingStr(f"child.{i}:1", counter) for i in range(width)],
            counter=counter,
        )
        ops = {1: SimpleNamespace(call_children=children, call_parent="self:1")}
        resolved_children, parent = _resolve_call_hierarchy(ops)  # type: ignore[arg-type]
        assert resolved_children == [f"child.{i}" for i in range(width)]
        assert parent == "self"
        return counter

    small = measure(150)
    large = measure(600)
    assert small.eq_calls <= 2 * 150
    assert large.eq_calls <= 2 * 600
    assert large.iter_calls == 1
    assert large.iter_steps == 600

    # Multi-pass union order, deduplication, and parent formatting.
    assert _resolve_call_hierarchy({}) == ([], None)
    multi_ops = {
        1: SimpleNamespace(call_children=["a:1", "b:1", "a:2"], call_parent="parent.sub:3"),
        2: SimpleNamespace(call_children=["b:2", "c:1"], call_parent="self:1"),
    }
    assert _resolve_call_hierarchy(multi_ops) == (["a", "b", "c"], "parent.sub")  # type: ignore[arg-type]
    self2_ops = {1: SimpleNamespace(call_children=[], call_parent="self:2")}
    assert _resolve_call_hierarchy(self2_ops) == ([], "self")  # type: ignore[arg-type]


class _LeafAdd(nn.Module):
    """Minimal one-op leaf module for wide hierarchy capture tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0


class _WideRootModel(nn.Module):
    """Wide root iterating a ``ModuleList`` so every block is a direct root child."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_LeafAdd() for _ in range(width)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

    def run_steps(self, x: torch.Tensor, steps: int = 3) -> torch.Tensor:
        for _ in range(steps):
            x = self(x)
        return x


class _WideContainerModel(nn.Module):
    """Single container submodule calling many direct children."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.container = _WideRootModel(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.container(x)


class _BoxWithShared(nn.Module):
    """Submodule holding an alias reference to a shared module."""

    def __init__(self, shared: nn.Module) -> None:
        super().__init__()
        self.inner = shared

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x) * 2.0


class _SharedAndRepeatedModel(nn.Module):
    """One shared module registered under multiple addresses and called at top and nested levels."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = _LeafAdd()
        self.dec = self.enc
        self.box = _BoxWithShared(self.enc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc(x)
        x = self.box(x)
        return self.dec(x)


def test_real_cpu_captures_wide_explicit_self_and_shared_modules() -> None:
    """Real CPU captures preserve exact module hierarchy and invariants across all shapes."""

    x = torch.randn(1, 4)

    # 1. Wide plain root (ModuleList iterated in root forward).
    wide_width = 80
    wide_trace = tl.trace(_WideRootModel(wide_width), x)
    try:
        assert check_metadata_invariants(wide_trace) is True
        expected_addrs = [f"blocks.{i}" for i in range(wide_width)]
        root = wide_trace.modules["self"]
        assert root.call_children == expected_addrs
        assert root.calls[0].call_children == [f"{addr}:1" for addr in expected_addrs]
        for addr in expected_addrs:
            mod = wide_trace.modules[addr]
            assert mod.call_parent == "self"
            assert mod.call_depth == 1
            assert mod.calls[0].call_parent == "self:1"
    finally:
        wide_trace.cleanup()

    # 2. Bound-method / explicit-self root called multiple times over wide children.
    bound_width = 30
    bound_trace = tl.trace(_WideRootModel(bound_width).run_steps, x)
    try:
        assert check_metadata_invariants(bound_trace) is True
        expected_addrs = [f"blocks.{i}" for i in range(bound_width)]
        root = bound_trace.modules["self"]
        assert root.num_calls == 3
        assert root.call_children == expected_addrs
        for step_idx, root_call in enumerate(root.calls.values(), start=1):
            assert root_call.label == f"self:{step_idx}"
            assert root_call.call_parent is None
            assert root_call.call_children == [f"{addr}:{step_idx}" for addr in expected_addrs]
        for addr in expected_addrs:
            mod = bound_trace.modules[addr]
            assert mod.num_calls == 3
            assert [call.call_parent for call in mod.calls.values()] == [
                "self:1",
                "self:2",
                "self:3",
            ]
    finally:
        bound_trace.cleanup()

    # 3. Wide container submodule (exercises module_children and _resolve_call_hierarchy).
    container_width = 40
    container_trace = tl.trace(_WideContainerModel(container_width), x)
    try:
        assert check_metadata_invariants(container_trace) is True
        expected_nested = [f"container.blocks.{i}" for i in range(container_width)]
        container = container_trace.modules["container"]
        assert container.call_parent == "self"
        assert container.call_children == expected_nested
        assert container.calls[0].call_children == [f"{addr}:1" for addr in expected_nested]
        for addr in expected_nested:
            assert container_trace.modules[addr].call_parent == "container"
    finally:
        container_trace.cleanup()

    # 4. Repeated and shared module called both at top level and inside a nested submodule.
    shared_trace = tl.trace(_SharedAndRepeatedModel(), x)
    try:
        assert check_metadata_invariants(shared_trace) is True
        root = shared_trace.modules["self"]
        assert root.call_children == ["enc", "box"]
        assert root.calls[0].call_children == ["enc:1", "box:1", "enc:3"]
        shared = shared_trace.modules["enc"]
        assert shared.num_calls == 3
        assert shared.all_addresses[0] == "enc"
        assert set(shared.all_addresses) == {"enc", "dec", "box.inner"}
        assert [call.call_parent for call in shared.calls.values()] == [
            "self:1",
            "box:1",
            "self:1",
        ]
        assert shared.call_parent == "self"
        box = shared_trace.modules["box"]
        assert box.call_children == ["enc"]
        assert box.calls[0].call_children == ["enc:2"]
    finally:
        shared_trace.cleanup()
