"""Fail-closed pre-landing gate covering Nightly-only checks and enforcing oracles.

Pull-request CI runs a single smoke row, lint, mypy, repository checks and
packaging tripwires. Several failure classes only surface in ``nightly.yml``:
the capture-characterization byte oracle, the pinned-environment numeral
census and generated ledgers, docstring coverage and runnable examples,
affected-test map freshness, governance/pin lockstep suites, and the
enforcing render/surface/R0/scorecard checks omitted from the minimal
``scripts/smoke_ci_parity.py`` command list.

This script runs those checks against the exact candidate tree in the pinned
enforcing environment (reusing ``scripts/smoke_ci_parity.py``) and optionally
writes a machine-readable JSON attestation binding the verdict to the exact
``HEAD`` commit SHA and tree SHA.

Usage::

    python scripts/prelanding_gate.py                         # Nightly-only checks
    python scripts/prelanding_gate.py --include-smoke -n 4    # plus smoke CI parity
    python scripts/prelanding_gate.py --expected-sha <SHA> --require-clean \\
        --attest outputs/prelanding-attestation.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import smoke_ci_parity as parity  # noqa: E402

PROJECT_ROOT = parity.PROJECT_ROOT
SCHEMA_VERSION = 1
_HEX_SHA = re.compile(r"^[0-9a-f]{40}$")

#: Executed-test floors kept in lockstep with ``.github/workflows/pr.yml`` and
#: ``.github/workflows/nightly.yml``.
CAPTURE_BYTE_ORACLE_FLOOR = "16"
RENDER_BYTE_ORACLE_FLOOR = "1"
SURFACE_BYTE_ORACLE_FLOOR = "6"
R0_MIN_PASSED = "71"
GOVERNANCE_EXECUTED_FLOOR = "300"
GOVERNANCE_SKIP_FRACTION = "0.15"

#: Nightly-only governance, docstring, affected-test-map, and oracle-lint test
#: modules that are not smoke-marked and therefore only run in ``nightly.yml``'s
#: not-slow tier.
NIGHTLY_GOVERNANCE_TEST_FILES: tuple[str, ...] = (
    "tests/test_affected_test_map.py",
    "tests/test_docstring_coverage.py",
    "tests/test_docstring_examples.py",
    "tests/oracles/test_oracle_w0_lints.py",
    "tests/test_coverage_floor_governance.py",
    "tests/test_mutation_driver_governance.py",
    "tests/test_mutation_preview_governance.py",
    "tests/test_ci_packaging_gates.py",
    "tests/test_backend_framework_pins.py",
    "tests/test_gate_infra_floor_drift.py",
    "tests/test_marker_lint.py",
    "tests/test_checks_scripts.py",
    "tests/test_packaging_diet.py",
    "tests/test_nightly_preview_selection.py",
    "tests/test_nightly_peer_recipe_leg.py",
    "tests/test_nightly_transformers_candidate_pin.py",
    "tests/backend_conformance/test_ci_zero_test_guard.py",
    "tests/test_prelanding_gate.py",
)

#: Ordered IDs of the required Nightly-only / enforcing-oracle checks.
REQUIRED_CHECK_IDS: tuple[str, ...] = (
    "ledgers",
    "repo-checks",
    "packaging-constraints",
    "capture-byte-oracle",
    "render-byte-oracle",
    "surface-byte-oracle",
    "r0-and-scorecard",
    "nightly-governance-and-docs",
)


class CandidateIdentityError(RuntimeError):
    """Raised when candidate commit identity or working-tree cleanliness fails."""


@dataclass(frozen=True)
class CheckStep:
    """One subprocess step belonging to a named pre-landing check."""

    argv: tuple[str, ...]
    env_overrides: tuple[tuple[str, str], ...] = ()
    forbid_output_regex: str = ""


@dataclass(frozen=True)
class CheckSpec:
    """Definition of one named pre-landing check."""

    id: str
    steps: tuple[CheckStep, ...]


@dataclass(frozen=True)
class CheckOutcome:
    """Measured outcome of one named pre-landing check."""

    id: str
    status: str
    exit_code: int
    duration_s: float
    detail: str = ""


@dataclass(frozen=True)
class GateResult:
    """Complete pre-landing run outcome and attestation payload."""

    exit_code: int
    attestation: dict[str, object]


def _git_output(repo: Path, *args: str) -> str:
    """Return stripped stdout from ``git -C repo ...`` or raise CandidateIdentityError."""

    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CandidateIdentityError(f"git {' '.join(args)} failed: {exc}") from None
    if proc.returncode != 0:
        raise CandidateIdentityError(
            f"git {' '.join(args)} exited {proc.returncode}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def verify_candidate_identity(
    repo: Path,
    *,
    expected_sha: str | None = None,
    require_clean: bool = False,
) -> tuple[str, str, bool]:
    """Verify HEAD SHA, tree SHA, and optional cleanliness; fail closed on mismatch."""

    if expected_sha is not None and not _HEX_SHA.fullmatch(expected_sha):
        raise CandidateIdentityError(
            f"expected_sha must be a 40-char lowercase hex SHA, got {expected_sha!r}"
        )
    head_sha = _git_output(repo, "rev-parse", "--verify", "HEAD^{commit}")
    head_tree = _git_output(repo, "rev-parse", "--verify", "HEAD^{tree}")
    if not _HEX_SHA.fullmatch(head_sha) or not _HEX_SHA.fullmatch(head_tree):
        raise CandidateIdentityError("could not resolve full HEAD commit and tree SHAs")
    if expected_sha is not None and head_sha != expected_sha:
        raise CandidateIdentityError(
            f"candidate SHA mismatch: expected {expected_sha}, checkout is at {head_sha}"
        )
    porcelain = _git_output(repo, "status", "--porcelain", "--untracked-files=normal")
    clean = porcelain == ""
    if require_clean and not clean:
        preview = "; ".join(porcelain.splitlines()[:5])
        raise CandidateIdentityError(f"candidate checkout is dirty: {preview}")
    return head_sha, head_tree, clean


def build_check_specs(python: Path, workers: int, tmp_dir: Path) -> list[CheckSpec]:
    """Build the ordered Nightly-only and enforcing-oracle check specifications."""

    py = str(python)
    pytest_cmd = (py, "-m", "pytest")
    floor_cmd = (py, "scripts/check_ci_executed_tests.py")
    capture_xml = str(tmp_dir / "capture-oracle.junit.xml")
    render_xml = str(tmp_dir / "render-byte-oracle.junit.xml")
    surface_xml = str(tmp_dir / "surface-byte-oracle.junit.xml")
    r0_xml = str(tmp_dir / "r0.junit.xml")
    gov_xml = str(tmp_dir / "nightly-governance.junit.xml")

    return [
        CheckSpec(
            id="ledgers",
            steps=(
                CheckStep(
                    argv=(py, "scripts/regen_ledgers.py", "--check"),
                    # Fail closed if the pinned numeral census or any ledger skips.
                    forbid_output_regex=r"(?m)^skip\s+",
                ),
            ),
        ),
        CheckSpec(
            id="repo-checks",
            steps=(
                CheckStep(
                    argv=(py, "scripts/checks/run_all.py"),
                    env_overrides=(("TORCHLENS_CHECKS_STRICT", "1"),),
                ),
            ),
        ),
        CheckSpec(
            id="packaging-constraints",
            steps=(
                CheckStep(argv=(py, "tools/packaging/generate_constraints.py", "--check")),
                CheckStep(argv=(py, "tools/ci_locks/generate_locks.py", "check")),
            ),
        ),
        CheckSpec(
            id="capture-byte-oracle",
            steps=(
                CheckStep(
                    argv=(
                        *pytest_cmd,
                        "tests/capture_oracle/",
                        "-m",
                        "slow",
                        "--tb=short",
                        "-q",
                        f"--junitxml={capture_xml}",
                    ),
                    env_overrides=(("TORCHLENS_ORACLE_ENFORCE", "1"),),
                ),
                CheckStep(argv=(*floor_cmd, capture_xml, CAPTURE_BYTE_ORACLE_FLOOR)),
            ),
        ),
        CheckSpec(
            id="render-byte-oracle",
            steps=(
                CheckStep(
                    argv=(
                        *pytest_cmd,
                        "tests/test_viz_render_identity_oracle.py",
                        "-m",
                        "heavy",
                        "--tb=short",
                        "-q",
                        f"--junitxml={render_xml}",
                    ),
                    env_overrides=(("TORCHLENS_RENDER_BYTE_ORACLE", "1"),),
                ),
                CheckStep(argv=(*floor_cmd, render_xml, RENDER_BYTE_ORACLE_FLOOR)),
            ),
        ),
        CheckSpec(
            id="surface-byte-oracle",
            steps=(
                CheckStep(
                    argv=(
                        *pytest_cmd,
                        "tests/surface_oracle/",
                        "-m",
                        "heavy",
                        "--tb=short",
                        "-q",
                        f"--junitxml={surface_xml}",
                    ),
                    env_overrides=(("TORCHLENS_ORACLE_ENFORCE", "1"),),
                ),
                CheckStep(argv=(*floor_cmd, surface_xml, SURFACE_BYTE_ORACLE_FLOOR)),
            ),
        ),
        CheckSpec(
            id="r0-and-scorecard",
            steps=(
                CheckStep(
                    argv=(
                        *pytest_cmd,
                        "tests/real_model/r0",
                        "-p",
                        "no:randomly",
                        "--tb=short",
                        "-q",
                        f"--junitxml={r0_xml}",
                    ),
                    env_overrides=(("TORCHLENS_REQUIRE_R0", "1"),),
                ),
                CheckStep(argv=(*floor_cmd, r0_xml, "0", "--min-passed", R0_MIN_PASSED)),
                CheckStep(
                    argv=(py, "-m", "tests.conformance.scorecard", "--backend", "torch", "--check")
                ),
            ),
        ),
        CheckSpec(
            id="nightly-governance-and-docs",
            steps=(
                CheckStep(
                    # Run in one process rather than fanning out xdist workers:
                    # test_marker_lint and test_docstring_examples each spawn
                    # collection/import work that multiplies peak RSS under -n.
                    argv=(
                        *pytest_cmd,
                        *NIGHTLY_GOVERNANCE_TEST_FILES,
                        "-m",
                        "not slow and not optional and not rare",
                        "--tb=short",
                        "-q",
                        f"--junitxml={gov_xml}",
                    ),
                ),
                CheckStep(
                    argv=(*floor_cmd, gov_xml, GOVERNANCE_EXECUTED_FLOOR, GOVERNANCE_SKIP_FRACTION)
                ),
            ),
        ),
    ]


def _run_step(step: CheckStep, repo: Path, base_env: dict[str, str]) -> tuple[int, str]:
    """Execute one step, streaming output to stdout while checking forbidden patterns."""

    env = {**base_env, **dict(step.env_overrides)}
    proc = subprocess.run(
        list(step.argv),
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        nonempty = [line.strip() for line in combined.splitlines() if line.strip()]
        failed_lines = [
            line for line in nonempty if line.startswith(("FAILED ", "ERROR ", "[FAIL]"))
        ]
        summary_lines = failed_lines[:6] if failed_lines else nonempty[-6:]
        return proc.returncode, " | ".join(summary_lines)[:400]
    if step.forbid_output_regex and re.search(step.forbid_output_regex, combined):
        matches = [
            line.strip()
            for line in combined.splitlines()
            if re.search(step.forbid_output_regex, line)
        ]
        return 1, f"forbidden skipped/degraded output detected: {'; '.join(matches[:4])}"[:400]
    return 0, ""


def _run_check(spec: CheckSpec, repo: Path, base_env: dict[str, str]) -> CheckOutcome:
    """Run every step in ``spec`` sequentially and return its outcome."""

    started = time.monotonic()
    print(f"\n=== [prelanding] {spec.id} ===", flush=True)
    for step in spec.steps:
        rc, detail = _run_step(step, repo, base_env)
        if rc != 0:
            elapsed = round(time.monotonic() - started, 2)
            print(f"[FAIL] {spec.id} (exit {rc}, {elapsed:.2f}s): {detail}", flush=True)
            return CheckOutcome(spec.id, "fail", rc, elapsed, detail)
    elapsed = round(time.monotonic() - started, 2)
    print(f"[PASS] {spec.id} ({elapsed:.2f}s)", flush=True)
    return CheckOutcome(spec.id, "pass", 0, elapsed)


def _write_attestation(path: Path, payload: dict[str, object]) -> None:
    """Atomically persist the JSON attestation to ``path``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_prelanding(
    python: Path,
    *,
    workers: int = 4,
    repo: Path = PROJECT_ROOT,
    expected_sha: str | None = None,
    require_clean: bool = False,
    include_smoke: bool = False,
    only: tuple[str, ...] = (),
    fail_fast: bool = False,
    attest_path: Path | None = None,
) -> GateResult:
    """Run the pre-landing checks against ``repo`` and optionally write an attestation."""

    started_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    candidate_sha, candidate_tree, clean_tree = verify_candidate_identity(
        repo, expected_sha=expected_sha, require_clean=require_clean
    )
    base_env = {**os.environ, **parity.SMOKE_ENV}
    outcomes: list[CheckOutcome] = []
    with tempfile.TemporaryDirectory(prefix="torchlens-prelanding-") as tmp:
        specs = build_check_specs(python, workers, Path(tmp))
        known_ids = {spec.id for spec in specs}
        unknown = [cid for cid in only if cid not in known_ids]
        if unknown:
            raise ValueError(f"unknown --only check id(s): {', '.join(unknown)}")
        selected = [spec for spec in specs if not only or spec.id in only]
        for spec in selected:
            outcome = _run_check(spec, repo, base_env)
            outcomes.append(outcome)
            if fail_fast and outcome.exit_code != 0:
                break
        if include_smoke and (not fail_fast or all(o.exit_code == 0 for o in outcomes)):
            smoke_started = time.monotonic()
            print("\n=== [prelanding] smoke-parity ===", flush=True)
            smoke_rc = parity.run_gate(python, workers, [])
            smoke_elapsed = round(time.monotonic() - smoke_started, 2)
            outcomes.append(
                CheckOutcome(
                    "smoke-parity",
                    "pass" if smoke_rc == 0 else "fail",
                    smoke_rc,
                    smoke_elapsed,
                    "" if smoke_rc == 0 else f"smoke_ci_parity exited {smoke_rc}",
                )
            )
    expected_ids = list(REQUIRED_CHECK_IDS) + (["smoke-parity"] if include_smoke else [])
    ran_ids = [o.id for o in outcomes]
    complete = not only and set(expected_ids) <= set(ran_ids)
    passed = complete and all(o.status == "pass" and o.exit_code == 0 for o in outcomes)
    attestation: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "complete": complete,
        "passed": passed,
        "candidate_sha": candidate_sha,
        "candidate_tree": candidate_tree,
        "clean_tree": clean_tree,
        "python": parity.PYTHON,
        "torch": parity.TORCH,
        "torchvision": parity.TORCHVISION,
        "transformers": parity.TRANSFORMERS,
        "include_smoke": include_smoke,
        "required_checks": expected_ids,
        "checks": [asdict(o) for o in outcomes],
        "started_at": started_iso,
        "ended_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if attest_path is not None:
        _write_attestation(attest_path, attestation)
    all_ran_ok = all(o.status == "pass" and o.exit_code == 0 for o in outcomes)
    exit_code = 0 if (all_ran_ok and (passed or bool(only))) else 1
    return GateResult(exit_code=exit_code, attestation=attestation)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", "--workers", type=int, default=4, help="xdist workers (CI: 4)")
    parser.add_argument(
        "--venv", type=Path, default=parity.DEFAULT_VENV, help="pinned venv directory"
    )
    parser.add_argument("--reinstall", action="store_true", help="rebuild the pinned venv")
    parser.add_argument(
        "--expected-sha", default=None, help="fail closed unless HEAD equals this 40-char SHA"
    )
    parser.add_argument(
        "--require-clean", action="store_true", help="fail closed when git status is dirty"
    )
    parser.add_argument(
        "--include-smoke", action="store_true", help="also run scripts/smoke_ci_parity.py"
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="run only the named check id(s) (partial; never complete)",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="stop after the first failing check"
    )
    parser.add_argument(
        "--attest", type=Path, default=None, help="write JSON attestation to this path"
    )
    parser.add_argument(
        "--list-checks", action="store_true", help="list required check ids and exit"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, verify candidate identity, prepare the venv, and run the gate."""

    args = _parse_args(argv)
    if args.list_checks:
        for cid in REQUIRED_CHECK_IDS:
            print(cid)
        return 0
    require_clean = args.require_clean or args.expected_sha is not None
    try:
        verify_candidate_identity(
            PROJECT_ROOT, expected_sha=args.expected_sha, require_clean=require_clean
        )
    except CandidateIdentityError as exc:
        print(f"prelanding_gate: REFUSED: {exc}", file=sys.stderr)
        return 2
    if shutil.which("dot") is None:
        print("prelanding_gate: Graphviz `dot` is required (CI apt-installs it)", file=sys.stderr)
        return 2
    python = parity.ensure_venv(args.venv.resolve(), args.reinstall)
    try:
        result = run_prelanding(
            python,
            workers=args.workers,
            repo=PROJECT_ROOT,
            expected_sha=args.expected_sha,
            require_clean=require_clean,
            include_smoke=args.include_smoke,
            only=tuple(args.only),
            fail_fast=args.fail_fast,
            attest_path=args.attest.resolve() if args.attest else None,
        )
    except (CandidateIdentityError, ValueError) as exc:
        print(f"prelanding_gate: REFUSED: {exc}", file=sys.stderr)
        return 2
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
