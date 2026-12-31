"""Hypothesis properties for the in-place-write-through-a-view bug family.

Each property states the general rule a group of past bug fixes broke, and
generates small programs that cover the family instead of pinning one model.

Rule 1, element-exact overlap: two strided views of one storage overlap exactly
when they share an element. A byte-interval test called the channel slices of
a batch overlapping (their element runs interleave), so an in-place write
through one slice relabeled its untouched siblings (fix 753ac071f9, "keep
in-place writes through a batched channel slice off its sibling slices").

Rule 2, replay of slice-and-write programs: for any program that splits a
tensor into slices, writes some of them in place, and recombines them, every
op's logged arguments and parents replay to the saved outputs, so public
forward validation passes. The same fix family covers argument binding when a
call reads a base and its written view (92a41b6d8b) and view-write relabels
(d9eff9aace, 6be1267037).

The nightly fresh-seed sweep sets ``TORCHLENS_FUZZ_SEED``; without it the
search is derandomized, so ordinary runs are reproducible.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

import torchlens as tl
from torchlens._io.format3 import values
from torchlens.backends.torch._storage_overlap import _strided_views_share_storage_elements
from torchlens.receptive_field._alias_geometry import _AliasCoordinatesUnavailableError
from torchlens.receptive_field._errors import ReceptiveFieldError
from torchlens.validation import last_validation_failure, validate_forward_pass

pytest.importorskip("hypothesis")
from hypothesis import (  # noqa: E402
    HealthCheck,
    example,
    given,
    seed,
    settings,
    strategies as st,  # noqa: E402
)

_FUZZ_SEED = os.environ.get("TORCHLENS_FUZZ_SEED")


def _bounded(max_examples: int):
    """Return the settings and seed decorators for one property.

    Allow up to 30 seconds per example for capture on busy runners.
    """

    configured = settings(
        max_examples=max_examples,
        deadline=30_000,
        derandomize=_FUZZ_SEED is None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )

    def apply(test):
        test = configured(test)
        return seed(int(_FUZZ_SEED))(test) if _FUZZ_SEED is not None else test

    return apply


# ---------------------------------------------------------------------------
# Rule 1: element-exact overlap against a brute-force oracle
# ---------------------------------------------------------------------------


@st.composite
def _strided_view(draw, base: torch.Tensor) -> torch.Tensor:
    """Draw a non-empty view of ``base`` built from permute, slice and select."""

    view = base.permute(*draw(st.permutations(range(base.dim()))))
    for dim in range(view.dim()):
        size = view.shape[dim]
        start = draw(st.integers(0, size - 1))
        stop = draw(st.integers(start + 1, size))
        step = draw(st.integers(1, 2))
        index = [slice(None)] * view.dim()
        index[dim] = slice(start, stop, step)
        view = view[tuple(index)]
    if view.dim() > 1 and draw(st.booleans()):
        dim = draw(st.integers(0, view.dim() - 1))
        view = view.select(dim, draw(st.integers(0, view.shape[dim] - 1)))
    return view


@st.composite
def _view_pairs(draw) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two views of one ``arange`` base, so element identity is the value."""

    shape = draw(st.lists(st.integers(1, 4), min_size=1, max_size=4))
    base = torch.arange(math.prod(shape)).reshape(shape)
    return draw(_strided_view(base)), draw(_strided_view(base))


def _share_elements(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Brute-force oracle: the views share an element of the base."""

    return bool(set(left.flatten().tolist()) & set(right.flatten().tolist()))


_BATCHED_BASE = torch.arange(2 * 9 * 4 * 5).reshape(2, 9, 4, 5)


@_bounded(300)
@given(_view_pairs())
@example(  # the batched channel slices of the fixed bug: disjoint, not overlapping
    (
        _BATCHED_BASE[:, 0:1],
        _BATCHED_BASE[:, 1:4],
    )
)
def _view_overlap_is_element_exact(pair: tuple[torch.Tensor, torch.Tensor]) -> None:
    """Two views overlap exactly when they share an element, in both argument orders."""

    left, right = pair
    expected = _share_elements(left, right)
    assert _strided_views_share_storage_elements(left, right) is expected, (
        f"shape/stride/offset {tuple(left.shape)}/{left.stride()}/{left.storage_offset()} vs "
        f"{tuple(right.shape)}/{right.stride()}/{right.storage_offset()}"
    )
    assert _strided_views_share_storage_elements(right, left) is expected


# ---------------------------------------------------------------------------
# Rule 2: slice, write in place, recombine; validation must pass
# ---------------------------------------------------------------------------

_WRITES = ("none", "clamp_", "relu_", "mul_", "add_")


@dataclass(frozen=True)
class _SliceProgram:
    """One generated split / write-in-place / recombine program."""

    batch: int
    channels: int
    bounds: tuple[tuple[int, int], ...]
    writes: tuple[str, ...]
    order: tuple[int, ...]
    write_after_cat: bool


def _write(view: torch.Tensor, kind: str) -> torch.Tensor:
    """Apply one in-place write through ``view`` (or none) and return it."""

    if kind == "clamp_":
        return view.clamp_(-0.25, 0.25)
    if kind == "relu_":
        return view.relu_()
    if kind == "mul_":
        return view.mul_(0.5)
    if kind == "add_":
        return view.add_(1.0)
    return view


class _SliceModel(nn.Module):
    """Run a ``_SliceProgram``: conv, channel slices, in-place writes, ``cat``."""

    def __init__(self, program: _SliceProgram) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.program = program
        self.conv = nn.Conv2d(2, program.channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Slice the conv output, write some slices in place, recombine them."""

        y = self.conv(x)
        parts = [
            _write(y[:, lo:hi], kind)
            for (lo, hi), kind in zip(self.program.bounds, self.program.writes, strict=True)
        ]
        out = torch.cat([parts[i] for i in self.program.order], dim=1)
        if self.program.write_after_cat:
            out[:, :1].clamp_(-0.5, 0.5)
        return out * 2.0


@st.composite
def _slice_programs(draw) -> _SliceProgram:
    """Draw a program over 3-8 channels cut into 2-5 slices."""

    channels = draw(st.integers(3, 8))
    cuts = sorted(draw(st.sets(st.integers(1, channels - 1), min_size=1, max_size=4)))
    bounds = tuple(zip([0, *cuts], [*cuts, channels], strict=True))
    writes = tuple(draw(st.sampled_from(_WRITES)) for _ in bounds)
    order = tuple(draw(st.permutations(range(len(bounds)))))
    keep = draw(st.integers(1, len(bounds)))
    return _SliceProgram(
        batch=draw(st.integers(1, 3)),
        channels=channels,
        bounds=bounds,
        writes=writes,
        order=order[:keep],
        write_after_cat=draw(st.booleans()),
    )


def test_recombined_slices_keep_the_pointwise_conv_grid(tmp_path: Path) -> None:
    """A write to one channel cannot move the spatial support of a sibling."""
    program = _SliceProgram(
        2,
        9,
        ((0, 1), (1, 4), (4, 5), (5, 9)),
        ("clamp_", "none", "clamp_", "relu_"),
        (0, 1),
        True,
    )
    model = _SliceModel(program).eval()
    x = torch.rand(2, 2, 3, 4)
    assert validate_forward_pass(model, x)
    trace = tl.trace(model, x)
    try:
        box = trace.output_ops[0].receptive_field.at("center")
        assert box.exact and not box.empty
        assert [(axis.clipped_start, axis.clipped_stop) for axis in box.axes[-2:]] == [
            (1, 2),
            (2, 3),
        ]
        saved = tmp_path / "sliced.tlspec"
        trace.save(saved, include_custom_attributes=False)
        loaded = tl.load(saved)
        try:
            with pytest.raises(
                _AliasCoordinatesUnavailableError, match="coordinates.*were not saved"
            ):
                loaded.output_ops[0].receptive_field.at("center")
            conv = next(op for op in loaded if op.func_name == "conv2d")
            assert conv.receptive_field.at("center").exact
        finally:
            loaded.cleanup()
    finally:
        trace.cleanup()


class _OverlappingReads(nn.Module):
    def __init__(self, sibling: bool) -> None:
        super().__init__()
        self.sibling = sibling
        self.conv = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.ones_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.conv(x)
        writer, sibling = base[:, :, :, :3], base[:, :, :, 1:]
        writer.relu_()
        return (sibling if self.sibling else writer) * 2


@pytest.mark.parametrize("sibling", [False, True])
def test_overlapping_read_uses_its_own_input_grid(sibling: bool) -> None:
    model = _OverlappingReads(sibling)
    x = torch.ones(1, 1, 2, 4, requires_grad=True)
    grad = torch.autograd.grad(model(x)[0, 0, 0, 0], x)[0]
    [(batch, channel, row, col)] = grad.nonzero().tolist()
    assert (batch, channel, row, col) == (0, 0, 0, int(sibling))
    trace = tl.trace(model, x.detach())
    try:
        box = trace.output_ops[0].receptive_field.at((row, 0))
        assert box.exact and not box.empty
        assert [(ax.clipped_start, ax.clipped_stop) for ax in box.axes[-2:]] == [
            (row, row + 1),
            (col, col + 1),
        ]
    finally:
        trace.cleanup()


@pytest.mark.parametrize("sibling", [False, True])
def test_legacy_alias_read_has_no_geometric_box(sibling, tmp_path, monkeypatch) -> None:
    """The pre-provenance wire layout cannot distinguish the two equal-shape reads."""
    object_state = values.object_state

    def legacy_state(value):
        state = object_state(value)
        state.pop("_coordinate_parent", None)
        return state

    monkeypatch.setattr(values, "object_state", legacy_state)
    trace = tl.trace(_OverlappingReads(sibling), torch.ones(1, 1, 2, 4))
    path = tmp_path / "legacy.tlspec"
    try:
        trace.save(path, include_source=False, include_custom_attributes=False)
    finally:
        trace.cleanup()
    loaded = tl.load(path)
    try:
        for unit in ("center", (0, 0)):
            with pytest.raises(ReceptiveFieldError, match="unavailable") as exc:
                loaded.output_ops[0].receptive_field.at(unit)
            assert type(exc.value) is ReceptiveFieldError
    finally:
        loaded.cleanup()


@_bounded(12)
@given(_slice_programs())
@example(  # the fixed bug's shape: batch 2, write through one slice, read its sibling
    _SliceProgram(
        batch=2,
        channels=9,
        bounds=((0, 1), (1, 4), (4, 5), (5, 9)),
        writes=("clamp_", "none", "clamp_", "relu_"),
        order=(0, 1),
        write_after_cat=True,
    )
)
@example(  # Nightly 13 Dec 2026: add_ then an in-place clamp_ that saturates every element
    _SliceProgram(
        batch=1,
        channels=7,
        bounds=((0, 1), (1, 3), (3, 4), (4, 7)),
        writes=("none", "none", "add_", "none"),
        order=(2,),
        write_after_cat=True,
    )
)
@example(  # Nightly 31 Dec 2026: the same saturated clamp_ at another slice layout
    _SliceProgram(
        batch=1,
        channels=7,
        bounds=((0, 3), (3, 4), (4, 5), (5, 7)),
        writes=("none", "add_", "none", "none"),
        order=(1,),
        write_after_cat=True,
    )
)
def _slice_write_programs_validate(program: _SliceProgram) -> None:
    """Forward validation passes for every slice-and-write program."""

    torch.manual_seed(1)
    x = torch.rand(program.batch, 2, 3, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = bool(validate_forward_pass(_SliceModel(program).eval(), x))
    assert ok, (program, last_validation_failure())


def _run_property(name: str) -> None:
    """Keep Hypothesis's GC timing callback out of subsequent capture tests."""

    subprocess.run(
        [sys.executable, "-m", "tests.test_properties_view_writes", name],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_view_overlap_is_element_exact() -> None:
    _run_property("overlap")


@pytest.mark.heavy
def test_slice_write_programs_validate() -> None:
    _run_property("slice-write")


if __name__ == "__main__":
    {"overlap": _view_overlap_is_element_exact, "slice-write": _slice_write_programs_validate}[
        sys.argv[1]
    ]()
