"""Module-held plain tensors read in ``forward`` are captured as buffer sources.

timm's EfficientViT (MSRA) long kept an eval-mode attention-bias cache: a plain tensor
in a dict attribute (``attention_bias_cache["cpu"]``), filled by the first forward
and indexed by ``getitem`` on every later one. On a warmed model the cached tensor
existed before the capture but carried no TorchLens provenance, so the ``getitem``
had no parent and validation called it a dangling node (``graph_connectivity``).
Model preparation already stamped plain tensor attributes and list/tuple items as
buffers; dict values and bounded nested list/tuple/dict values now get the same buffer
source (address ``<attr>[<key>]...``, the key a dot-free rendering of ``repr(key)``).
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import pytest
import torch
from torch import nn

import torchlens as tl


class _DictCachedBias(nn.Module):
    """EfficientViT-shaped: an eval-mode dict cache of an indexed bias table."""

    def __init__(self) -> None:
        super().__init__()
        self.biases = nn.Parameter(torch.randn(3, 16))
        self.register_buffer("idxs", torch.randint(0, 16, (5, 5)), persistent=False)
        self.cache: dict[str, torch.Tensor] = {}

    def get_bias(self, device: torch.device) -> torch.Tensor:
        if self.training:
            return self.biases[:, self.idxs]
        key = str(device)
        if key not in self.cache:
            self.cache[key] = self.biases[:, self.idxs]
        return self.cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.get_bias(x.device)
        out = x
        for head in range(3):
            out = out + bias[head]
        return out


def _warm(model: nn.Module, x: torch.Tensor) -> nn.Module:
    model.eval()
    with torch.no_grad():
        model(x)
    return model


def _eager(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return copy.deepcopy(model)(x)


def _buffer_addresses(trace: Any) -> list[str]:
    return [trace._layer_dict_all_keys[label].buffer_address for label in trace.buffer_layers]


# Kept by shrink-r4 (per-id subset rule): sole coverage of campaign mutant kills.
def test_cold_dict_cache_filled_inside_forward_is_not_module_state() -> None:
    # Cold: the cache is empty at preparation and filled by an op inside the
    # forward, so the cached value is an ordinary logged op output, never a buffer.
    torch.manual_seed(0)
    x = torch.randn(2, 5, 5)
    model = _DictCachedBias().eval()
    trace = tl.trace(copy.deepcopy(model), x)
    assert _buffer_addresses(trace) == ["idxs"]
    assert [op.type for op in trace._layer_list] == [
        "input",
        "buffer",
        "getitem",
        "getitem",
        "add",
        "getitem",
        "add",
        "getitem",
        "add",
        "output",
    ]


class _SameRepr:
    """A hashable key whose distinct instances all render the same."""

    def __repr__(self) -> str:
        return "k"


# Kept by shrink-r4 (per-id subset rule): sole coverage of backends/torch/_held_tensor_scan.py.
def test_iter_module_held_plain_tensors_holder_shapes_and_unique_names() -> None:
    from torchlens.backends.torch._held_tensor_scan import iter_module_held_plain_tensors

    module = nn.Linear(2, 2)
    plain = torch.zeros(1)
    listed = torch.ones(1)
    by_str = torch.full((1,), 2.0)
    by_int = torch.full((1,), 3.0)
    by_str_one = torch.full((1,), 4.0)
    by_tuple = torch.full((1,), 5.0)
    first_k, second_k = torch.full((1,), 6.0), torch.full((1,), 7.0)
    module.plain = plain
    module.listed = [listed, "skip", nn.Parameter(torch.zeros(1))]
    module.cache = {
        "cpu": by_str,
        1: by_int,
        "1": by_str_one,
        (0, 1): by_tuple,
        "p": 7,
        _SameRepr(): first_k,
        _SameRepr(): second_k,
    }
    module._private = {"hidden": torch.zeros(1)}
    module.tl_meta = torch.zeros(1)
    found = list(iter_module_held_plain_tensors(module))
    names = [name for name, _ in found]
    assert names == [
        "plain",
        "listed.0",
        "cache['cpu']",
        "cache[1]",
        "cache['1']",
        "cache[(0, 1)]",
        "cache[k]",
        "cache[k]#2",
    ]
    tensors = dict(found)
    assert tensors["plain"] is plain
    assert tensors["listed.0"] is listed
    assert tensors["cache['cpu']"] is by_str
    # Keys that print alike (1 and "1", two same-repr objects) both keep a source.
    assert tensors["cache[1]"] is by_int
    assert tensors["cache['1']"] is by_str_one
    assert tensors["cache[(0, 1)]"] is by_tuple
    assert tensors["cache[k]"] is first_k
    assert tensors["cache[k]#2"] is second_k
    # Registered parameters/buffers live in the private registries, never here.
    assert "weight" not in names and "bias" not in names


# Kept by shrink-r4 (per-id subset rule): sole coverage of campaign mutant kills.
def test_iter_module_held_plain_tensors_walks_nested_containers() -> None:
    from torchlens.backends.torch._held_tensor_scan import iter_module_held_plain_tensors

    module = nn.Module()
    deep = torch.zeros(1)
    cycle: list[Any] = [torch.ones(1)]
    cycle.append(cycle)
    module.cache = {"outer": {"cpu": deep}, "lists": [torch.ones(1), (torch.ones(1),)]}
    module.pairs = [(torch.ones(1), torch.ones(1))]
    module.cycle = cycle
    names = [name for name, _ in iter_module_held_plain_tensors(module)]
    assert names == [
        "cache['outer']['cpu']",
        "cache['lists'][0]",
        "cache['lists'][1][0]",
        "pairs.0[0]",
        "pairs.0[1]",
        "cycle.0",
    ]


def _tensor_free_holders() -> dict[str, Any]:
    """The review's tensor-free holder shapes (round-3 review jobs ``rv3-mt-c1``/``-c2``)."""

    return {
        "config": {"a": {"b": {"c": {"d": [1, 2, 3], "e": {"f": "x"}}}}},
        "merges": [(str(i), str(i + 1)) for i in range(5000)],
        "rows": [[float(i), float(i) / 2] for i in range(4900)],
        "box": {"merges": [(str(i), str(i + 1)) for i in range(5000)]},
    }


# Kept by shrink-r4 (per-id subset rule): sole coverage of backends/torch/_held_tensor_scan.py, campaign mutant kills.
def test_held_scan_cuts_only_where_a_tensor_lies_past_the_bound() -> None:
    from torchlens.backends.torch._held_tensor_scan import (
        _HELD_SCAN_MAX_OBJECTS,
        iter_module_held_plain_tensors,
    )

    # Two containers at the depth bound: only the one holding a tensor (however deep,
    # behind scalars) is cut; the scalar-only sibling is not.
    module = nn.Module()
    module.deep = {
        "a": {"b": {"c": {"plain": [1, 2], "held": {"e": {"f": ["s", torch.zeros(1)]}}}}}
    }
    cut: list[str] = []
    assert list(iter_module_held_plain_tensors(module, cut)) == []
    assert cut == ["deep['a']['b']['c']['held'] (depth bound 4)"]

    # Tensor-free containers do not count toward the object bound: every tensor
    # interleaved with 5000 string pairs is yielded.
    mixed = nn.Module()
    mixed.merges = [(str(i), str(i + 1)) for i in range(5000)]
    mixed.merges[4999] = (torch.zeros(1),)
    mixed.cache = {"merges": mixed.merges, "t": torch.zeros(1)}
    cut = []
    names = [name for name, _ in iter_module_held_plain_tensors(mixed, cut)]
    assert names == ["merges.4999[0]", "cache['t']"]
    assert cut == []

    # Tensors past the object bound are still cut, also when each sits in a tuple.
    many = nn.Module()
    many.pairs = {"p": [(torch.zeros(1),) for _ in range(_HELD_SCAN_MAX_OBJECTS + 2)]}
    cut = []
    names = [name for name, _ in iter_module_held_plain_tensors(many, cut)]
    assert len(names) == _HELD_SCAN_MAX_OBJECTS
    assert cut == [
        f"pairs['p'][{_HELD_SCAN_MAX_OBJECTS}][0] (object bound {_HELD_SCAN_MAX_OBJECTS})"
    ]


# Kept by shrink-r4 (per-id subset rule): sole coverage of backends/torch/_held_tensor_scan.py, campaign mutant kills.
def test_held_scan_discloses_the_visit_cap_only_when_items_are_left() -> None:
    from torchlens.backends.torch._held_tensor_scan import (
        _HELD_SCAN_MAX_VISITS,
        iter_module_held_plain_tensors,
    )

    # Exactly the cap examined and nothing left: silent.
    full = nn.Module()
    full.vocab = {str(index): index for index in range(_HELD_SCAN_MAX_VISITS)}
    cut: list[str] = []
    assert list(iter_module_held_plain_tensors(full, cut, "enc")) == []
    assert cut == []

    # One item more: the tensor declared after the vocab is never examined, and the
    # cut names the module and the container where the scan ended.
    over = nn.Module()
    over.vocab = {str(index): index for index in range(_HELD_SCAN_MAX_VISITS + 1)}
    over.cache = {"cpu": torch.zeros(1)}
    cut = []
    assert list(iter_module_held_plain_tensors(over, cut, "enc")) == []
    assert cut == ["enc.vocab (visit cap 65536 items)"]

    # The cap also ends a detect-only search below the depth bound.
    deep = nn.Module()
    deep.d = {"a": {"b": {"c": {"big": list(range(_HELD_SCAN_MAX_VISITS + 5))}}}}
    cut = []
    assert list(iter_module_held_plain_tensors(deep, cut)) == []
    assert cut == ["d['a']['b']['c']['big'] (visit cap 65536 items)"]

    # The round-3 tensor-free shapes (5000-item tables) stay far below the cap.
    for attr, value in _tensor_free_holders().items():
        module = nn.Module()
        setattr(module, attr, value)
        cut = []
        assert list(iter_module_held_plain_tensors(module, cut)) == []
        assert cut == [], attr


# Kept by shrink-r4 (per-id subset rule): sole coverage of campaign mutant kills.
def test_depth_cut_ignores_tensors_stamped_elsewhere_in_the_module() -> None:
    from torchlens.backends.torch._held_tensor_scan import iter_module_held_plain_tensors

    shared = torch.zeros(1)
    for order in ("shallow_first", "deep_first"):
        module = nn.Module()
        holders = {"a": {"t": shared}, "b": {"p": {"q": {"r": {"s": {"deep": shared}}}}}}
        for attr in holders if order == "shallow_first" else reversed(list(holders)):
            setattr(module, attr, holders[attr])
        cut: list[str] = []
        names = [name for name, _ in iter_module_held_plain_tensors(module, cut)]
        assert names == ["a['t']"], order
        assert cut == [], order

    # A registered buffer referenced past the depth bound resolves through its own stamp.
    registered = nn.Module()
    registered.register_buffer("buf", torch.zeros(1))
    registered.b = {"p": {"q": {"r": {"s": {"deep": registered.buf}}}}}
    cut = []
    assert list(iter_module_held_plain_tensors(registered, cut)) == []
    assert cut == []

    # Narrowness: the same cut that also hides an unstamped tensor is still disclosed.
    mixed = nn.Module()
    mixed.a = {"t": shared}
    mixed.b = {"p": {"q": {"r": {"s": {"deep": shared, "lost": torch.zeros(1)}}}}}
    cut = []
    assert [name for name, _ in iter_module_held_plain_tensors(mixed, cut)] == ["a['t']"]
    assert cut == ["b['p']['q']['r']['s'] (depth bound 4)"]


class _TensorFreeHolders(nn.Module):
    """Tensor-free holders (deep config dict, merge and coordinate tables) plus a read."""

    def __init__(self) -> None:
        super().__init__()
        for attr, value in _tensor_free_holders().items():
            setattr(self, attr, value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


def _held_scan_warnings(model: nn.Module, x: torch.Tensor) -> tuple[Any, list[str]]:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        trace = tl.trace(model, x)
    return trace, [str(w.message) for w in record if "stopped scanning" in str(w.message)]


# Kept by shrink-r4 (per-id subset rule): sole coverage of _capture_state_helpers.py.
def test_tensor_free_holders_capture_without_a_scan_warning() -> None:
    x = torch.randn(5)
    for _ in range(2):  # the false positive repeated on every capture
        trace, fired = _held_scan_warnings(_TensorFreeHolders(), x)
        assert fired == []
        assert [op.type for op in trace._layer_list] == ["input", "relu", "output"]


class _CollidingKeys(nn.Module):
    """Two cached tensors under keys that printed alike in the old rendering."""

    def __init__(self, first: Any, second: Any) -> None:
        super().__init__()
        self.first, self.second = first, second
        self.cache: dict[Any, torch.Tensor] = {first: torch.randn(5), second: torch.randn(5)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.cache[self.first][0] + self.cache[self.second][1]


# Kept by shrink-r4 (per-id subset rule): sole coverage of _plain_attr_fidelity.py.
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(_SameRepr(), _SameRepr(), ["cache[k]", "cache[k]#2"])],
    ids=["same_repr"],
)
def test_colliding_key_renderings_each_get_a_buffer_source(
    first: Any, second: Any, expected: list[str]
) -> None:
    torch.manual_seed(0)
    x = torch.randn(5)
    model = _CollidingKeys(first, second)
    trace = tl.trace(model, x)
    assert sorted(_buffer_addresses(trace)) == sorted(expected)
    getitems = [op for op in trace._layer_list if op.type == "getitem"]
    assert len(getitems) == 2
    assert all(len(op.parents) == 1 for op in getitems)
    assert {trace._layer_dict_all_keys[op.parents[0]].type for op in getitems} == {"buffer"}
    assert torch.equal(trace[trace.output_layers[0]].out, _eager(model, x))
    assert tl.validate(model, x, scope="forward") is True


class _VocabThenCache(nn.Module):
    """A tensor read in forward but held after more items than the visit cap."""

    def __init__(self) -> None:
        super().__init__()
        self.vocab = {str(index): index for index in range(70_000)}
        self.cache = {"cpu": torch.randn(5)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.cache["cpu"])


# Kept by shrink-r4 (per-id subset rule): sole coverage of _capture_honesty.py, _data_classes/op.py, _plain_attr_fidelity.py ....
@pytest.mark.parametrize(
    ("model_cls", "cut_note"),
    [
        (_VocabThenCache, "vocab (visit cap 65536 items)"),
    ],
)
def test_missed_held_tensor_is_disclosed_and_fails_forward_validation(
    model_cls: type[nn.Module], cut_note: str
) -> None:
    """A scan cut is disclosed AND fails forward validation, though the read is sourced.

    The coded scan warning names the cut. The read tensor past the cut is still
    pre-forward model state, so the late index gives it a buffer source at first use
    (no source-less argument, no generic no-provenance warning). The persisted
    scan-cut advisory still fails forward validation on the ``source_provenance``
    check.
    """

    from torchlens.validation import last_validation_failure

    torch.manual_seed(0)
    x = torch.randn(5)
    model = model_cls()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        trace = tl.trace(model, x)
    scan = [w.message for w in record if "stopped scanning" in str(w.message)]
    assert len(scan) == 1
    assert getattr(scan[0], "fields", {}).get("code") == "held_tensor_scan_truncated"
    assert cut_note in str(scan[0])
    assert not any("no graph/source provenance" in str(w.message) for w in record)
    assert _buffer_addresses(trace) == ["cache['cpu']"]
    assert [op.type for op in trace._layer_list] == ["input", "buffer", "add", "relu", "output"]
    assert torch.equal(trace[trace.output_layers[0]].out, _eager(model, x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert tl.validate(copy.deepcopy(model), x, scope="forward") is False
    failure = last_validation_failure()
    assert failure is not None and failure.check_name == "source_provenance"
    assert failure.extra["reasons"] == ["held_tensor_scan_truncated"]
    assert cut_note in failure.message


class _SharedPastDepth(nn.Module):
    """One tensor held shallow and again past the depth bound; the deep path is read."""

    def __init__(self) -> None:
        super().__init__()
        shared = torch.randn(5)
        self.b = {"p": {"q": {"r": {"s": {"deep": shared}}}}}
        self.a = {"t": shared}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b["p"]["q"]["r"]["s"]["deep"]


# Kept by shrink-r4 (per-id subset rule): sole coverage of _plain_attr_fidelity.py.
def test_tensor_stamped_shallow_is_not_disclosed_past_the_depth_cut() -> None:
    x = torch.randn(5)
    model = _SharedPastDepth()
    trace, fired = _held_scan_warnings(model, x)
    assert fired == []
    assert _buffer_addresses(trace) == ["a['t']"]
    assert tl.validate(copy.deepcopy(model), x, scope="forward") is True


# Kept by shrink-r4 (per-id subset rule): sole coverage of _io/runnable.py, campaign mutant kills.
def test_runnable_save_refuses_a_dict_held_source_typed(tmp_path: Any) -> None:
    # Pre-existing limit: a module-held plain tensor has no captured state-dict slot or
    # initializer recipe, so the runnable tier refuses it typed instead of replaying it.
    from torchlens.errors import RunnablePreflightError

    torch.manual_seed(0)
    x = torch.randn(2, 5, 5)
    model = _warm(_DictCachedBias(), x)  # kept alive: runnable save reads live state
    trace = tl.trace(model, x)
    with pytest.raises(RunnablePreflightError, match="tensor_constant_unsupported"):
        trace.save(tmp_path / "held.tlspec", level="runnable")


def _hold_attention_bias_caches(model: nn.Module) -> int:
    """Give every attention-bias module the eval-mode dict cache timm used to ship.

    The cache belongs to the test, so the real-model coverage does not move with timm's
    internals.
    """
    # timm 1.0.32 kept the cache only under no_grad and timm 1.1.0 removed it.

    def cached_biases(self: Any, *_device: Any) -> torch.Tensor:
        if "cpu" not in self.attention_bias_cache:
            self.attention_bias_cache["cpu"] = self.attention_biases[:, self.attention_bias_idxs]
        return self.attention_bias_cache["cpu"]

    holders = [module for module in model.modules() if hasattr(module, "get_attention_biases")]
    for module in holders:
        base = type(module)
        module.__class__ = type(base.__name__, (base,), {"get_attention_biases": cached_biases})
        module.attention_bias_cache = {}
    return len(holders)


@pytest.mark.slow
def test_warm_timm_efficientvit_m1_captures_and_validates() -> None:
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    x = torch.randn(1, 3, 224, 224)
    released = _warm(timm.create_model("efficientvit_m1", pretrained=False), x)
    model = copy.deepcopy(released)
    holder_count = _hold_attention_bias_caches(model)
    assert holder_count
    _warm(model, x)
    eager_out = _eager(model, x)
    assert torch.allclose(eager_out, _eager(released, x))
    with torch.no_grad():
        trace = tl.trace(copy.deepcopy(model), x)
    cache_addresses = [a for a in _buffer_addresses(trace) if "attention_bias_cache" in a]
    assert len(cache_addresses) == holder_count
    assert all(address.endswith(".attention_bias_cache['cpu']") for address in cache_addresses)
    assert torch.allclose(trace[trace.output_layers[0]].out, eager_out)
    with torch.no_grad():
        assert tl.validate(copy.deepcopy(model), x, scope="forward") is True
        assert tl.validate(copy.deepcopy(released), x, scope="forward") is True
