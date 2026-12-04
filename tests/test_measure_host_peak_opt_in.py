"""measure.2: CPU peaks are opt-in, and a default capture never writes the host mark.

JMT's walk, measure.2 (b), 28 Oct 2026: "Make it opt-in; report CPU peaks as
unavailable otherwise." Measuring a CPU peak resets the process-wide resident
high-water mark (``VmHWM``), which also resets the caller's own ``ru_maxrss``
and cannot be undone. ``CaptureOptions(measure_host_peak_memory=True)`` opts in;
by default nothing is written and the CPU forward and backward peaks read
``None`` with :data:`CPU_PEAK_NOT_REQUESTED_REASON`.

The untouched-mark test is armed by its own positive control: the same reading
drops under the opt-in, so the detector sees a reset when one happens.
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from _format3_envelope import set_cell
from _fresh_plant import PLANT_BYTES, needs_vmhwm_reset, touch_fresh_plant
from torch import nn

import torchlens as tl
from torchlens._capture.peak_memory import CPU_PEAK_NOT_REQUESTED_REASON
from torchlens._io import ArtifactError
from torchlens._observe._peaks import pass_peak_facts
from torchlens.options import CaptureOptions

MARGIN = 2**20
HOST = CaptureOptions(measure_host_peak_memory=True)

procfs = pytest.mark.skipif(
    not (Path("/proc/self/status").exists() and os.access("/proc/self/clear_refs", os.W_OK)),
    reason="the resident high-water reset is Linux procfs only (skipped by design)",
)


def _vm_hwm() -> int:
    """The raw kernel ``VmHWM`` in bytes (no lag correction: the mark itself)."""

    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    raise AssertionError("no VmHWM line")


def _ru_maxrss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class _Planting(nn.Module):
    """Writes and frees a fresh 64 MiB mapping inside its forward."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        touch_fresh_plant().close()
        return self.fc(x)


def _capture_with_backward(capture: CaptureOptions | None = None, plant: bool = False) -> Any:
    """A CPU capture plus one logged backward, optionally planting in both passes."""

    torch.manual_seed(0)
    model = (_Planting() if plant else nn.Linear(4, 4)).train()
    trace = tl.trace(model, torch.randn(2, 4), capture=capture)
    out = trace[trace.output_layers[0]].out
    if plant:
        out.register_hook(lambda grad: touch_fresh_plant().close())
    trace.backward(out.sum())
    return trace


def _raise_mark_above_rss() -> None:
    """Leave the process high-water mark a full plant above the current RSS."""

    touch_fresh_plant().close()


@procfs
def test_default_capture_leaves_the_process_high_water_mark_untouched() -> None:
    _raise_mark_above_rss()
    hwm_before, maxrss_before = _vm_hwm(), _ru_maxrss()
    trace = _capture_with_backward()
    try:
        # Without a reset the mark only ever rises; a reset drops it to the
        # current RSS, a full plant below the mark raised above.
        assert _vm_hwm() >= hwm_before
        assert _ru_maxrss() >= maxrss_before
        assert trace.provenance.forward_memory_backend == "cpu"
        assert trace.cost.forward_peak_memory is None
        assert trace.cost.forward_peak_memory_reason == CPU_PEAK_NOT_REQUESTED_REASON
        assert trace.provenance.backward_memory_backend == "cpu"
        assert trace.cost.backward_peak_memory is None
        assert trace.backward_peak_memory_reason == CPU_PEAK_NOT_REQUESTED_REASON
        assert "measure_host_peak_memory=True" in CPU_PEAK_NOT_REQUESTED_REASON
        pair = trace.cost.forward_peak_memory_pair
        assert pair is not None
        assert (pair["resident"], pair["resident_basis"]) == (None, "not_requested")
        for which in ("forward", "backward"):
            facts = pass_peak_facts(trace, which)
            assert facts.value_bytes is None
            assert facts.meaning == CPU_PEAK_NOT_REQUESTED_REASON
    finally:
        trace.cleanup()


@needs_vmhwm_reset
def test_the_untouched_mark_detector_sees_the_opt_in_reset() -> None:
    """Positive control: under the opt-in the same reading drops by about a plant."""

    _raise_mark_above_rss()
    hwm_before = _vm_hwm()
    trace = _capture_with_backward(HOST)
    try:
        assert _vm_hwm() < hwm_before - PLANT_BYTES // 2
    finally:
        trace.cleanup()


@needs_vmhwm_reset
def test_opt_in_measures_the_planted_buffer_as_before() -> None:
    """Measure both planted peaks in a process with no earlier test allocations."""

    # An unrelated release during capture subtracts from the net resident
    # growth even when every page of our plant is newly mapped and written.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_measure_host_peak_opt_in import _assert_planted_peaks; _assert_planted_peaks()",
        ],
        cwd=Path(__file__).resolve().parent,
        check=True,
    )


def _assert_planted_peaks() -> None:
    """Exercise real forward and backward brackets and propagate either assertion."""

    trace = _capture_with_backward(HOST, plant=True)
    try:
        assert int(trace.cost.forward_peak_memory) >= PLANT_BYTES - MARGIN
        assert trace.cost.forward_peak_memory_reason is None
        assert int(trace.cost.backward_peak_memory) >= PLANT_BYTES - MARGIN
        assert trace.backward_peak_memory_reason is None
        assert trace.cost.forward_peak_memory_pair["resident_basis"] == "per_capture"
    finally:
        trace.cleanup()


# shrink-r4: rows kept carry a sole library arc or a campaign kill; the others were proven redundant (slice 1 evidence)
@pytest.mark.parametrize(
    ("peak", "reason", "why"),
    [
        (None, 5, "not_a_string"),
    ],
)
def test_malformed_backward_reason_refuses_at_load(
    tmp_path: Path, peak: Any, reason: Any, why: str
) -> None:
    trace = _capture_with_backward(HOST)
    trace._cost_backward_peak_memory = peak
    path = tmp_path / f"forged_{why}.tlspec"
    trace.save(path)
    # The 3.0 save refuses a malformed reason, so the forgery is planted on disk and re-digested.
    set_cell(path, "trace", "backward_peak_memory_reason", 0, reason)

    with pytest.raises(ArtifactError) as excinfo:
        tl.load(path)
    assert excinfo.value.fields["code"] == "artifact_backward_peak_memory_invalid"
    assert excinfo.value.fields["reason"] == why
