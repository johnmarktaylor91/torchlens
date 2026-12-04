"""Unit and contract tests for ``scripts/prelanding_gate.py`` and ``scripts/smoke_ci_parity.py``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _load_script(name: str, rel_path: str) -> ModuleType:
    """Import a standalone script module by repository-relative path."""

    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "core.hooksPath", "/dev/null")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-qm", "initial")
    sha = _git(repo, "rev-parse", "HEAD")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    return repo, sha, tree


def test_prelanding_specs_and_files_exist() -> None:
    """Every listed governance test file exists and required check IDs match built specs."""

    gate = _load_script("_test_prelanding_gate_mod", "scripts/prelanding_gate.py")
    specs = gate.build_check_specs(Path("/fake/python"), 4, Path("/tmp/preland"))
    assert tuple(spec.id for spec in specs) == gate.REQUIRED_CHECK_IDS
    assert len(gate.NIGHTLY_GOVERNANCE_TEST_FILES) >= 15
    for rel in gate.NIGHTLY_GOVERNANCE_TEST_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing governance test file in prelanding_gate: {rel}"


def test_prelanding_floors_stay_in_lockstep_with_workflows() -> None:
    """Executed-test floors in ``scripts/prelanding_gate.py`` match ``nightly.yml`` and ``pr.yml``."""

    gate = _load_script("_test_prelanding_floors_mod", "scripts/prelanding_gate.py")
    nightly = yaml.safe_load((WORKFLOWS / "nightly.yml").read_text(encoding="utf-8"))
    capture_steps = nightly["jobs"]["capture-byte-oracle"]["steps"]
    capture_floor = next(
        s["run"]
        for s in capture_steps
        if "capture-oracle.junit.xml" in s.get("run", "") and "legs.floor" in s.get("run", "")
    )
    assert f"capture-oracle.junit.xml {gate.CAPTURE_BYTE_ORACLE_FLOOR}" in capture_floor

    pr = yaml.safe_load((WORKFLOWS / "pr.yml").read_text(encoding="utf-8"))
    smoke_steps = pr["jobs"]["smoke"]["steps"]
    joined = "\n".join(s.get("run", "") for s in smoke_steps)
    assert f"render-byte-oracle.junit.xml {gate.RENDER_BYTE_ORACLE_FLOOR}" in joined
    assert f"surface-byte-oracle.junit.xml {gate.SURFACE_BYTE_ORACLE_FLOOR}" in joined
    assert f"--min-passed {gate.R0_MIN_PASSED}" in joined


def test_candidate_identity_fail_closed(tmp_path: Path) -> None:
    """Candidate SHA and cleanliness checks fail closed on mismatch, bad SHA, or dirty tree."""

    gate = _load_script("_test_prelanding_id_mod", "scripts/prelanding_gate.py")
    repo, sha, tree = _init_repo(tmp_path)

    got_sha, got_tree, clean = gate.verify_candidate_identity(
        repo, expected_sha=sha, require_clean=True
    )
    assert (got_sha, got_tree, clean) == (sha, tree, True)

    wrong_sha = ("0" if sha[0] != "0" else "1") + sha[1:]
    with pytest.raises(gate.CandidateIdentityError, match="candidate SHA mismatch"):
        gate.verify_candidate_identity(repo, expected_sha=wrong_sha, require_clean=True)

    with pytest.raises(gate.CandidateIdentityError, match="40-char"):
        gate.verify_candidate_identity(repo, expected_sha="HEAD")

    (repo / "dirty.txt").write_text("untracked\n", encoding="utf-8")
    with pytest.raises(gate.CandidateIdentityError, match="dirty"):
        gate.verify_candidate_identity(repo, expected_sha=sha, require_clean=True)

    _, _, clean_dirty = gate.verify_candidate_identity(repo, expected_sha=sha, require_clean=False)
    assert clean_dirty is False


def test_ledgers_step_fails_closed_when_output_reports_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-exit ledger run that skipped a host-sensitive ledger fails closed."""

    gate = _load_script("_test_prelanding_skip_mod", "scripts/prelanding_gate.py")
    step = gate.CheckStep(
        argv=("python", "scripts/regen_ledgers.py", "--check"),
        forbid_output_regex=r"(?m)^skip\s+",
    )
    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0,
            stdout="ok     where-index\nskip   numeral_baseline: requires python 3.10\n",
            stderr="",
        ),
    )
    rc, detail = gate._run_step(step, tmp_path, {})
    assert rc == 1
    assert "skip   numeral_baseline" in detail


def test_run_prelanding_attestation_pass_fail_and_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attestation binds exact candidate SHA/tree, fails closed on any failing step, and marks --only incomplete."""

    gate = _load_script("_test_prelanding_run_mod", "scripts/prelanding_gate.py")
    repo, sha, tree = _init_repo(tmp_path)
    attest = tmp_path / "out" / "attestation.json"
    real_run = subprocess.run

    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda argv, **kw: (
            real_run(argv, **kw)
            if argv[0] == "git"
            else SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
        ),
    )
    ok_result = gate.run_prelanding(
        Path("/fake/python"),
        repo=repo,
        expected_sha=sha,
        require_clean=True,
        attest_path=attest,
    )
    assert ok_result.exit_code == 0
    saved = json.loads(attest.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["complete"] is True
    assert saved["passed"] is True
    assert saved["candidate_sha"] == sha
    assert saved["candidate_tree"] == tree
    assert saved["clean_tree"] is True
    assert [c["id"] for c in saved["checks"]] == list(gate.REQUIRED_CHECK_IDS)

    # Partial --only run: exits 0 when the selected check passes, but complete=False and passed=False.
    partial_attest = tmp_path / "out" / "partial.json"
    partial = gate.run_prelanding(
        Path("/fake/python"),
        repo=repo,
        expected_sha=sha,
        require_clean=True,
        only=("ledgers",),
        attest_path=partial_attest,
    )
    assert partial.exit_code == 0
    assert partial.attestation["complete"] is False
    assert partial.attestation["passed"] is False

    # Failing step: exit_code=1, passed=False, attestation still written with failing check.
    fail_attest = tmp_path / "out" / "fail.json"

    def fail_repo_checks(argv: list[str], **kw: object) -> object:
        if argv[0] == "git":
            return real_run(argv, **kw)  # type: ignore[arg-type]
        if any("run_all.py" in str(tok) for tok in argv):
            return SimpleNamespace(returncode=1, stdout="[FAIL] file-cap\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(gate.subprocess, "run", fail_repo_checks)
    failed = gate.run_prelanding(
        Path("/fake/python"),
        repo=repo,
        expected_sha=sha,
        require_clean=True,
        attest_path=fail_attest,
    )
    assert failed.exit_code == 1
    saved_fail = json.loads(fail_attest.read_text(encoding="utf-8"))
    assert saved_fail["passed"] is False
    by_id = {row["id"]: row for row in saved_fail["checks"]}
    assert by_id["repo-checks"]["status"] == "fail"
    assert by_id["repo-checks"]["exit_code"] == 1


def test_smoke_ci_parity_venv_lock_and_prelanding_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``smoke_ci_parity`` serializes concurrent venv builds outside the repo and supports ``--prelanding``."""

    parity = _load_script("_test_smoke_parity_mod", "scripts/smoke_ci_parity.py")
    venv = tmp_path / "shared-venv"
    events: list[tuple[str, float]] = []

    def worker(label: str) -> None:
        with parity._venv_lock(venv):
            events.append((f"{label}-enter", time.monotonic()))
            time.sleep(0.05)
            events.append((f"{label}-exit", time.monotonic()))

    t1 = threading.Thread(target=worker, args=("a",))
    t2 = threading.Thread(target=worker, args=("b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    # Second caller must enter only after the first exits, and no lock file is placed inside tmp_path.
    assert events[0][0].endswith("-enter") and events[1][0].endswith("-exit")
    assert events[2][0].endswith("-enter") and events[3][0].endswith("-exit")
    assert not list(tmp_path.glob("*.lock"))

    # --prelanding runs prelanding_gate only when smoke succeeds.
    called: list[str] = []
    monkeypatch.setattr(parity.shutil, "which", lambda _name: "/usr/bin/dot")
    monkeypatch.setattr(parity, "ensure_venv", lambda _v, _r: Path("/fake/python"))
    monkeypatch.setattr(parity, "run_gate", lambda *_a: called.append("smoke") or 1)
    assert parity.main(["--prelanding"]) == 1
    assert called == ["smoke"]

    fake_preland = SimpleNamespace(
        run_prelanding=lambda py, workers=4: (
            called.append(f"prelanding:{workers}") or SimpleNamespace(exit_code=0)
        )
    )
    monkeypatch.setitem(sys.modules, "prelanding_gate", fake_preland)
    monkeypatch.setattr(parity, "run_gate", lambda *_a: called.append("smoke2") or 0)
    assert parity.main(["-n", "2", "--prelanding"]) == 0
    assert called == ["smoke", "smoke2", "prelanding:2"]
