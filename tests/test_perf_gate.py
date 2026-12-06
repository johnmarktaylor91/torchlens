"""Tests for P6 benchmark gate and generated performance snippets."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from pathlib import Path
from types import FrameType

import pytest
import torch
from torch import nn

import torchlens as tl
from benchmarks.generate_perf_numbers import render_numbers_markdown
from benchmarks.perf_gate import compare_gate_payloads, normalize_gate_payload
from benchmarks.perf_suite import (
    _assert_baseline_status_writable,
    _validate_baseline_status_args,
)
from torchlens._postprocess import ast_branches
from torchlens._postprocess.loop_grouping_adapter import (
    FrontierNodes,
    _pop_frontier_node,
)
from torchlens.backends.torch.model_prep import _traverse_model_modules


def _row(
    model: str,
    device: str,
    operation: str,
    median_ms: float,
    *,
    iqr_ms: float = 1.0,
    status: str = "ok",
    cpu_median_ms: float | None = None,
    cpu_iqr_ms: float | None = None,
) -> dict[str, object]:
    """Build one synthetic benchmark row.

    Parameters
    ----------
    model:
        Model identifier.
    device:
        Device identifier.
    operation:
        Operation identifier.
    median_ms:
        Median timing.
    iqr_ms:
        Interquartile range timing.
    status:
        Row status.
    cpu_median_ms:
        Optional process-CPU median timing. The gate is CPU-authoritative
        for TorchLens-owned rows; omit only for rows exercising the
        wall-clock legacy fallback.
    cpu_iqr_ms:
        Optional process-CPU interquartile range timing.

    Returns
    -------
    dict[str, object]
        Benchmark row.
    """

    timing: dict[str, object] = {
        "median_ms": median_ms,
        "iqr_ms": iqr_ms,
    }
    if cpu_median_ms is not None:
        timing["cpu_median_ms"] = cpu_median_ms
    if cpu_iqr_ms is not None:
        timing["cpu_iqr_ms"] = cpu_iqr_ms
    return {
        "model": model,
        "device": device,
        "operation": operation,
        "label": operation,
        "status": status,
        "passes": {"timing": {"timing": timing}},
    }


def _payload(rows: list[dict[str, object]]) -> dict[str, object]:
    """Build a synthetic gate payload.

    Parameters
    ----------
    rows:
        Gate rows.

    Returns
    -------
    dict[str, object]
        Gate payload.
    """

    return normalize_gate_payload(
        {
            "date": "2026-06-12",
            "environment": {"torchlens_git_sha": "abc1234"},
            "rows": rows,
        }
    )


def _write_perf_source(tmp_path: Path, index: int) -> Path:
    """Write a distinct Python source file for AST cache tests.

    Parameters
    ----------
    tmp_path:
        Temporary directory for generated source files.
    index:
        Distinct numeric suffix and return value.

    Returns
    -------
    Path
        Path to the generated source file.
    """

    path = tmp_path / f"perf_cache_{index}.py"
    path.write_text(f"def forward():\n    return {index}\n", encoding="utf-8")
    return path


class _PinnedSmallCaptureChain(nn.Module):
    """Exact deterministic workload for the small-capture ratio gate."""

    def __init__(self, depth: int) -> None:
        """Store the number of eager ReLU calls."""

        super().__init__()
        self.depth = depth

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Apply the pinned number of ReLU operations."""

        for _ in range(self.depth):
            value = torch.relu(value)
        return value


def _interleaved_median_capture_ms(models: list[nn.Module], value: torch.Tensor) -> list[float]:
    """Return per-model median capture times, measured ROUND-ROBIN.

    Process-CPU clock, not wall (r7 R30, sol b4 MED): the wall spelling
    demonstrated a red/green flip on the SAME tip purely from runner load
    (fixed_cost_ratio 0.556 loaded vs 0.352 isolated). The neighboring main
    perf gate is process-CPU-authoritative; the ratio gate follows the same
    discipline (threads are already pinned to 1 by the caller).

    Interleaved, not sequential (r7 fresh-env gate finding): measuring the
    three sizes in blocks let monotonic ambient drift (cold caches warming,
    background GC decaying, CPU frequency ramp) land disproportionately on
    whichever size ran FIRST -- a cold combined session measured the 1-op
    fixed cost at 22.9ms vs 13.4ms isolated and flipped the ratio red.
    Round-robin sampling spreads any drift evenly across all sizes, so the
    RATIO (the thing under test) stays drift-invariant.
    """

    for model in models:
        for _ in range(3):
            tl.trace(model, value).cleanup()
    gc.collect()
    samples: list[list[float]] = [[] for _ in models]
    for _ in range(9):
        for index, model in enumerate(models):
            start = time.process_time_ns()
            trace = tl.trace(model, value)
            samples[index].append(time.process_time_ns() - start)
            trace.cleanup()
    return [statistics.median(rows) / 1_000_000 for rows in samples]


def _pinned_small_capture_medians() -> list[float]:
    """Measure the pinned chain workload with torch pinned to one thread.

    Returns
    -------
    list[float]
        Median process-CPU capture milliseconds for the pinned chain depths, shortest first.
    """

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _interleaved_median_capture_ms(
            [
                _PinnedSmallCaptureChain(1),
                _PinnedSmallCaptureChain(16),
                _PinnedSmallCaptureChain(64),
            ],
            torch.ones(8),
        )
    finally:
        torch.set_num_threads(original_threads)


def _profiled_call_count(action: Callable[[], object]) -> int:
    """Count the Python and builtin calls ``action`` makes, through a chained profile hook.

    Parameters
    ----------
    action:
        Zero-argument callable to run under the counting hook.

    Returns
    -------
    int
        Number of ``call`` plus ``c_call`` profile events while ``action`` ran.
    """

    counted = 0

    def hook(_frame: FrameType, event: str, _arg: object) -> None:
        nonlocal counted
        if event in ("call", "c_call"):
            counted += 1

    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        action()
    finally:
        sys.setprofile(previous)
    return counted


def _pinned_small_capture_call_counts(*, doubled_floor: bool = False) -> list[int]:
    """Count the calls of one steady-state capture of each pinned chain depth.

    The count is a deterministic counter for the same per-capture work the
    process-CPU medians time: it does not depend on the host's CPU model, its
    clock or its load.

    Parameters
    ----------
    doubled_floor:
        Synthetic regression for the gate's own true-positive test. Each counted
        capture first runs one extra capture of the shortest chain, which repeats
        TorchLens's whole fixed per-capture work.

    Returns
    -------
    list[int]
        Profile call counts of one capture per pinned chain depth, shortest first.
    """

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        models = [_PinnedSmallCaptureChain(depth) for depth in (1, 16, 64)]
        value = torch.ones(8)
        for model in models:
            for _ in range(3):
                tl.trace(model, value).cleanup()
        traces: list[tl.Trace] = []

        def capture(model: nn.Module) -> None:
            if doubled_floor:
                traces.append(tl.trace(models[0], value))
            traces.append(tl.trace(model, value))

        counts = []
        for model in models:
            counts.append(_profiled_call_count(lambda model=model: capture(model)))
            for trace in traces:
                trace.cleanup()
            traces.clear()
        return counts
    finally:
        torch.set_num_threads(original_threads)


_CLEAN_PROCESS_CODE = """
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("_perf_gate_clean_process", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
if sys.argv[2] == "measure":
    print("MEDIANS " + json.dumps(module._pinned_small_capture_medians()))
doubled_floor = sys.argv[2] == "doubled-floor"
counts = module._pinned_small_capture_call_counts(doubled_floor=doubled_floor)
print("COUNTS " + json.dumps(counts))
"""


def _clean_process_small_capture(mode: str) -> dict[str, list[float]]:
    """Run the pinned small-capture measurement in a fresh interpreter.

    The model classes stay defined in this file (loaded by path in the child), so the
    capture sees the same forward source as an in-process run.

    Parameters
    ----------
    mode:
        ``"measure"`` for the process-CPU medians and the call counts,
        ``"doubled-floor"`` for the call counts of the synthetic doubled fixed floor.

    Returns
    -------
    dict[str, list[float]]
        ``"COUNTS"`` (call counts per pinned depth) and, in ``"measure"`` mode,
        ``"MEDIANS"`` (median process-CPU capture milliseconds per pinned depth).
    """

    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _CLEAN_PROCESS_CODE, str(Path(__file__).resolve()), mode],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    readings: dict[str, list[float]] = {}
    for line in proc.stdout.splitlines():
        key, _, payload = line.partition(" ")
        if key in ("MEDIANS", "COUNTS"):
            readings[key] = [float(value) for value in json.loads(payload)]
    if proc.returncode != 0 or "COUNTS" not in readings:
        pytest.fail(
            f"clean-process measurement failed (rc={proc.returncode}):\n{proc.stderr[-4000:]}"
        )
    return readings


def _fixed_and_slope_ratios(per_depth: list[float]) -> tuple[float, float]:
    """Return the fixed-cost ratio and the slope ratio of three pinned-depth readings.

    Parameters
    ----------
    per_depth:
        Readings for the pinned chain depths, shortest first.

    Returns
    -------
    tuple[float, float]
        ``one / sixteen`` and the late-to-early per-op slope ratio.
    """

    one_op, sixteen_op, sixty_four_op = per_depth
    early_slope = (sixteen_op - one_op) / 15
    late_slope = (sixty_four_op - sixteen_op) / 48
    return one_op / sixteen_op, late_slope / early_slope


# The fixed-cost line on the deterministic call-count ratio. A healthy tree
# counts 0.335 (1-op 34,393 calls, 16-op 102,590, 64-op 317,252 on python 3.10
# and torch 2.13, identical on every host measured, 6 Dec 2026) and the doubled
# fixed floor of the true-positive test counts 0.508. 0.40 lets the fixed floor
# grow by at most about 37 percent relative to the per-op cost, no wider than the
# old 0.55 process-CPU line allowed on the box it was calibrated on (0.46 healthy
# there, about 47 percent).
_CALL_COUNT_FIXED_RATIO_LINE = 0.40


@pytest.mark.heavy
@pytest.mark.serial
def test_pinned_small_capture_fixed_cost_ratio_gate() -> None:
    # heavy, not unmarked (b2 R41 round 5): the moment serial stopped being a
    # budget exemption, this 27-capture ratio gate measured 13.8s CPU in a
    # loaded session — squarely in the 5-20s heavy band the tier docs define.
    """A doubled fixed capture floor cannot hide behind large-model timings.

    The gate measures the capture's fixed cost in a clean process: the pinned
    workload runs in a fresh interpreter, so the ratio does not depend on how
    many modules, loggers or objects the hosting test session has accumulated.
    The fixed-cost line is enforced on deterministic call counts; the
    process-CPU fixed ratio is reported beside them.
    """

    # Clean process, not in-session (nfr-perf, 2026-11-05): per-capture work that
    # scales with the host process (the belt pre-filter over sys.modules, logger
    # cache clears) raised the 1-op fixed cost by 1-6 ms late in a single-process
    # nightly shard, which read 0.563 on a tree whose clean-process ratio is ~0.43.
    readings = _clean_process_small_capture("measure")
    one_op_ms, sixteen_op_ms, sixty_four_op_ms = readings["MEDIANS"]
    time_fixed_ratio, time_slope_ratio = _fixed_and_slope_ratios(readings["MEDIANS"])
    count_fixed_ratio, count_slope_ratio = _fixed_and_slope_ratios(readings["COUNTS"])
    one_op_calls, sixteen_op_calls, sixty_four_op_calls = (int(n) for n in readings["COUNTS"])
    print(
        "pinned small-capture gate: "
        f"1={one_op_ms:.3f}ms 16={sixteen_op_ms:.3f}ms 64={sixty_four_op_ms:.3f}ms "
        f"fixed_ratio={time_fixed_ratio:.3f} slope_ratio={time_slope_ratio:.3f} (reported); "
        f"calls 1={one_op_calls} 16={sixteen_op_calls} 64={sixty_four_op_calls} "
        f"call_fixed_ratio={count_fixed_ratio:.3f} call_slope_ratio={count_slope_ratio:.3f}"
    )
    # Call counts, not process-CPU time, carry the fixed-cost line (6 Dec 2026
    # Nightly red, fixed_ratio 0.566 on an unchanged tree). The process-CPU ratio
    # is a property of the runner's CPU model as much as of TorchLens: on GitHub's
    # ubuntu-24.04 pool a healthy tree read 0.39-0.45 on AMD EPYC 7763 runners and
    # 0.51-0.57 on AMD EPYC 9V45 runners, so the old 0.55 line failed healthy trees
    # on 9V45 and passed a synthetic doubled floor (0.548-0.550) on fast 7763s.
    # The call counts were identical on all 13 hosts measured. History of the old
    # process-CPU line: 0.48 -> 0.55 (2026-08-16 fw7settle, bisected to e763548a r8
    # R39), when the wrong-trace cache trio deleted the module-namespace slot memo
    # as provably unsound and the session-end sweep began paying one fresh
    # isinstance pass per capture. Tracking exactly-stamped tensors instead of
    # sweeping namespaces would win that cost back -- follow-up, not a gate loosen.
    assert count_fixed_ratio < _CALL_COUNT_FIXED_RATIO_LINE
    assert 0.45 < count_slope_ratio < 2.25
    assert 0.45 < time_slope_ratio < 2.25


@pytest.mark.heavy
def test_pinned_small_capture_gate_fails_a_doubled_fixed_floor() -> None:
    """The call-count fixed-cost line fails a synthetic doubled fixed floor.

    Every counted capture first repeats TorchLens's fixed per-capture work through an
    extra capture of the shortest chain; the gate's line must read that as a failure.
    """

    counts = _clean_process_small_capture("doubled-floor")["COUNTS"]
    count_fixed_ratio, _ = _fixed_and_slope_ratios(counts)
    print(f"doubled fixed floor: calls {counts} call_fixed_ratio={count_fixed_ratio:.3f}")
    assert count_fixed_ratio >= _CALL_COUNT_FIXED_RATIO_LINE


# Kept by shrink-r4 (per-id subset rule): sole coverage of _postprocess/ast_branches.py.
def test_ast_file_cache_respects_lru_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AST file cache evicts least-recently-used entries beyond the configured cap."""

    cap = 3
    ast_branches.invalidate_cache()
    monkeypatch.setattr(ast_branches, "_FILE_CACHE_MAX_SIZE", cap)
    paths = [_write_perf_source(tmp_path, index) for index in range(cap + 2)]

    try:
        first_index = ast_branches.get_file_index(str(paths[0]))
        assert first_index is not None

        for path in paths[1:cap]:
            assert ast_branches.get_file_index(str(path)) is not None

        assert ast_branches.get_file_index(str(paths[0])) is first_index

        for path in paths[cap:]:
            assert ast_branches.get_file_index(str(path)) is not None

        assert len(ast_branches._file_cache) <= cap
        assert str(paths[0]) in ast_branches._file_cache
        assert str(paths[1]) not in ast_branches._file_cache
    finally:
        ast_branches.invalidate_cache()


def test_perf_gate_compare_passes_within_tolerance() -> None:
    """Regression gate accepts rows inside the baseline-derived tolerance.

    Rows carry process-CPU statistics because the gate is CPU-authoritative
    for TorchLens-owned rows: a wall-clock-only ``tl_trace`` row BLOCKS by
    default (covered in ``test_perf_gate_wiring.py``).
    """

    baseline = _payload(
        [
            _row(
                "resnet18",
                "cpu",
                "tl_trace",
                100.0,
                iqr_ms=3.0,
                cpu_median_ms=100.0,
                cpu_iqr_ms=3.0,
            )
        ]
    )
    current = _payload(
        [
            _row(
                "resnet18",
                "cpu",
                "tl_trace",
                109.0,
                iqr_ms=6.0,
                cpu_median_ms=109.0,
                cpu_iqr_ms=6.0,
            )
        ]
    )

    comparison = compare_gate_payloads(baseline, current)

    assert comparison["passed"] is True
    assert comparison["checks"][0]["metric"] == "process_cpu"
    assert comparison["checks"][0]["tolerance_ms"] == 10.0


def test_perf_gate_compare_fails_regression_beyond_tolerance() -> None:
    """Regression gate rejects median slowdowns beyond tolerance.

    CPU-authoritative rows, so the FAIL verdict comes from the tolerance
    math itself, not from the wall-clock-fallback block.
    """

    baseline = _payload(
        [
            _row(
                "resnet18",
                "cpu",
                "tl_trace",
                100.0,
                iqr_ms=1.0,
                cpu_median_ms=100.0,
                cpu_iqr_ms=1.0,
            )
        ]
    )
    current = _payload(
        [
            _row(
                "resnet18",
                "cpu",
                "tl_trace",
                130.0,
                iqr_ms=1.0,
                cpu_median_ms=130.0,
                cpu_iqr_ms=1.0,
            )
        ]
    )

    comparison = compare_gate_payloads(baseline, current)

    assert comparison["passed"] is False
    assert comparison["checks"][0]["metric"] == "process_cpu"
    assert comparison["wall_clock_fallback_blocking_rows"] == []
    assert comparison["regressions"][0]["delta_ms"] == 30.0


def test_perf_gate_requires_current_torchlens_rows_ok() -> None:
    """Regression gate rejects skipped or errored current TorchLens rows."""

    baseline = _payload([_row("resnet18", "cpu", "fastlog_halt_25", 10.0)])
    current = _payload([_row("resnet18", "cpu", "fastlog_halt_25", 9.0, status="skipped")])

    comparison = compare_gate_payloads(baseline, current)

    assert comparison["passed"] is False
    assert comparison["status_failures"] == [
        {"model": "resnet18", "device": "cpu", "operation": "fastlog_halt_25", "status": "skipped"}
    ]


def test_generated_numbers_print_halt_headline_only_when_sub_raw() -> None:
    """Generator prints the fractional-x halt headline only when measured sub-1.0x."""

    faster_payload = _payload(
        [
            _row("resnet18", "cpu", "raw_forward", 20.0),
            _row("resnet18", "cpu", "fastlog_halt_25", 18.0),
        ]
    )
    slower_payload = _payload(
        [
            _row("resnet18", "cpu", "raw_forward", 20.0),
            _row("resnet18", "cpu", "fastlog_halt_25", 21.0),
        ]
    )

    faster = render_numbers_markdown(faster_payload)
    slower = render_numbers_markdown(slower_payload)

    assert "Headline: measured `fastlog_halt_25` is 0.90x raw forward" in faster
    assert "Headline: measured `fastlog_halt_25`" not in slower
    assert "| resnet18 | cpu | fastlog_halt_25 | 21.0 | 1.05x | ok |" in slower


def test_generated_numbers_suppress_halt_headline_for_provisional_baseline() -> None:
    """Generator suppresses the halt headline for provisional baselines."""

    payload = _payload(
        [
            _row("resnet18", "cpu", "raw_forward", 20.0),
            _row("resnet18", "cpu", "fastlog_halt_25", 18.0),
        ]
    )
    payload["baseline_status"] = "provisional"

    markdown = render_numbers_markdown(payload)

    assert "Headline: measured `fastlog_halt_25`" not in markdown


def test_generated_numbers_emit_halt_headline_for_canonical_baseline() -> None:
    """Generator emits the halt headline for canonical baselines."""

    payload = _payload(
        [
            _row("resnet18", "cpu", "raw_forward", 20.0),
            _row("resnet18", "cpu", "fastlog_halt_25", 18.0),
        ]
    )
    payload["baseline_status"] = "canonical"

    markdown = render_numbers_markdown(payload)

    assert "Headline: measured `fastlog_halt_25` is 0.90x raw forward" in markdown


def test_canonical_baseline_rejects_smoke_mode() -> None:
    """Canonical baseline stamping rejects smoke runs."""

    args = argparse.Namespace(
        baseline_status="canonical",
        smoke=True,
        addendum_no_save=False,
    )

    with pytest.raises(SystemExit, match="requires a complete full run"):
        _validate_baseline_status_args(args)


def test_canonical_baseline_rejects_addendum_no_save_mode() -> None:
    """Canonical baseline stamping rejects addendum-only runs."""

    args = argparse.Namespace(
        baseline_status="canonical",
        smoke=False,
        addendum_no_save=True,
    )

    with pytest.raises(SystemExit, match="requires a complete full run"):
        _validate_baseline_status_args(args)


def test_partial_payload_is_not_writable_as_canonical() -> None:
    """Canonical baseline stamping rejects incomplete assembled payloads."""

    payload = {
        "baseline_status": "canonical",
        "status": "partial",
    }

    with pytest.raises(SystemExit, match="requires an ok run status"):
        _assert_baseline_status_writable(payload)


def test_emit_tensor_grad_event_populates_profile_buckets() -> None:
    """Tensor grad hooks record P6 profiling buckets for later optimization."""

    model = nn.Linear(3, 2)
    x = torch.randn(1, 3, requires_grad=True)
    trace = tl.trace(model, x, capture=tl.options.CaptureOptions(backward_ready=True))

    trace.backward(trace[trace.output_layers[0]].out.sum())

    timings = trace._phase_timings
    assert timings["backward_grad_event_ensure_stream"]["count"] >= 1
    assert timings["backward_grad_event_ensure_pass"]["count"] >= 1
    assert timings["backward_grad_event_payload"]["count"] >= 1
    assert timings["backward_grad_event_append"]["count"] >= 1


# Kept by shrink-r4 (per-id subset rule): sole coverage of _postprocess/loop_grouping_adapter.py.
def test_loop_frontier_uses_deque_fifo_order() -> None:
    """Frontier popping is direction-major FIFO with deque-backed candidates."""

    frontier_nodes: FrontierNodes = OrderedDict(
        [
            ("sg1", {"children": deque(["c1", "c2"]), "parents": deque(["p1"])}),
            ("sg2", {"children": deque(["c3"]), "parents": deque(["p2"])}),
        ]
    )

    assert isinstance(frontier_nodes["sg1"]["children"], deque)
    # Direction-major on purpose: every subgraph's children drain before any
    # parents so a loop-carried value shared between a child frontier and a
    # parent frontier is absorbed through its child position first.
    assert _pop_frontier_node(frontier_nodes) == ("c1", "children", "sg1")
    assert _pop_frontier_node(frontier_nodes) == ("c2", "children", "sg1")
    assert _pop_frontier_node(frontier_nodes) == ("c3", "children", "sg2")
    assert _pop_frontier_node(frontier_nodes) == ("p1", "parents", "sg1")
    assert _pop_frontier_node(frontier_nodes) == ("p2", "parents", "sg2")
    assert _pop_frontier_node(frontier_nodes) == (None, None, None)


# Kept by shrink-r4 (per-id subset rule): sole coverage of campaign mutant kills.
def test_model_module_traversal_child_addresses_match_named_modules() -> None:
    """Incremental traversal addresses match PyTorch's dotted module names."""

    model = nn.Sequential(
        OrderedDict(
            [
                ("stem", nn.Linear(2, 2)),
                ("block", nn.Sequential(OrderedDict([("act", nn.ReLU())]))),
            ]
        )
    )
    visited_addresses: list[str] = []
    child_addresses: list[str] = []

    def _visitor(
        module: nn.Module,
        address: str,
        child_entries: list[tuple[str, nn.Module, str]],
        is_root: bool,
    ) -> None:
        """Collect traversal addresses for comparison with ``named_modules``."""

        del module, is_root
        visited_addresses.append(address)
        child_addresses.extend(child_address for _, _, child_address in child_entries)

    _traverse_model_modules(model, _visitor)

    expected_addresses = [name for name, _ in model.named_modules()]
    assert visited_addresses == expected_addresses
    assert child_addresses == expected_addresses[1:]
