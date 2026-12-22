"""The nightly dependency audit blocks on advisories that an upgrade can clear."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from scripts import audit_dependencies as audit

NOW = datetime(2026, 12, 22, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=audit.GRACE_DAYS)
RECENT = OLD + timedelta(seconds=1)
NIGHTLY = Path(__file__).parents[1] / ".github" / "workflows" / "nightly.yml"


def _report(*fix_versions: str) -> dict[str, Any]:
    """Build a pip-audit report with one advisory against pillow 13.0.0."""
    advisory = {"id": "CVE-1", "aliases": ["GHSA-1"], "fix_versions": list(fix_versions)}
    return {
        "dependencies": [
            {"name": "torch", "skip_reason": "local version"},
            {"name": "numpy", "version": "2.4.0", "vulns": []},
            {"name": "pillow", "version": "13.0.0", "vulns": [advisory]},
        ]
    }


@pytest.mark.parametrize(
    ("fix_versions", "published", "blocking"),
    [
        pytest.param([], {}, False, id="no-fix-listed"),
        pytest.param(["13.1.0"], {}, False, id="fix-listed-but-not-released"),
        pytest.param(["12.9.1"], {"12.9.1": OLD}, False, id="only-an-older-line-is-fixed"),
        pytest.param(["13.1.0rc1"], {"13.1.0rc1": OLD}, False, id="only-a-prerelease"),
        pytest.param(["13.1.0"], {"13.1.0": RECENT}, False, id="inside-the-grace-period"),
        pytest.param(["13.1.0"], {"13.1.0": OLD}, True, id="fix-available"),
        pytest.param(
            ["13.0.1", "13.1.0"], {"13.0.1": OLD, "13.1.0": RECENT}, True, id="earliest-fix-counts"
        ),
    ],
)
def test_advisory_blocks_only_when_an_upgrade_clears_it(
    fix_versions: list[str], published: dict[str, datetime], blocking: bool
) -> None:
    """A newer published fix past the grace period blocks; anything else warns."""
    findings = audit.judge_report(
        _report(*fix_versions), lambda _package, version: published.get(version), NOW
    )
    assert [finding.blocking for finding in findings] == [blocking]
    assert "CVE-1, GHSA-1" in str(findings[0])


def _fake_pip_audit(monkeypatch: pytest.MonkeyPatch, status: int, output: str | None) -> None:
    """Replace the pip-audit process with one that writes ``output`` and exits ``status``."""

    def run(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        """Write the report where pip-audit was told to."""
        if output is not None:
            Path(command[command.index("--output") + 1]).write_text(output, encoding="utf-8")
        return subprocess.CompletedProcess(command, status)

    monkeypatch.setattr(audit.subprocess, "run", run)


@pytest.mark.parametrize(
    ("status", "output"),
    [
        pytest.param(1, None, id="crashed"),
        pytest.param(1, "not json", id="unreadable"),
        pytest.param(0, '{"dependencies": []}', id="audited-nothing"),
        pytest.param(0, json.dumps(_report()), id="advisory-with-success-status"),
        pytest.param(
            1,
            '{"dependencies": [{"name": "numpy", "version": "2.4.0", "vulns": []}]}',
            id="failure-status-without-advisory",
        ),
    ],
)
def test_audit_without_a_trustworthy_report_fails(
    monkeypatch: pytest.MonkeyPatch, status: int, output: str | None
) -> None:
    """A broken audit never passes as a clean one."""
    _fake_pip_audit(monkeypatch, status, output)
    assert audit.main([]) == 2


@pytest.mark.parametrize(("released", "expected"), [(None, 0), (OLD, 1)])
def test_main_reports_every_advisory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    released: datetime | None,
    expected: int,
) -> None:
    """An advisory without a fix passes, but stays visible in the log and the summary."""
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(audit, "pypi_release_date", lambda _package, _version: released)
    _fake_pip_audit(monkeypatch, 1, json.dumps(_report("13.1.0")))
    assert audit.main([]) == expected
    level = "error" if expected else "warning"
    assert f"::{level} title=Dependency audit::pillow 13.0.0: CVE-1" in capsys.readouterr().out
    assert "pillow 13.0.0: CVE-1" in summary.read_text(encoding="utf-8")


def test_unanswered_pypi_lookup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lookup error is no verdict, while a version PyPI lacks is not a release."""

    def answer(code: int) -> Any:
        """Return an opener that raises the given HTTP status."""

        def urlopen(url: str, timeout: float) -> Any:
            """Raise the HTTP status."""
            raise urllib.error.HTTPError(url, code, "status", None, None)  # type: ignore[arg-type]

        return urlopen

    monkeypatch.setattr(audit.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(audit.urllib.request, "urlopen", answer(404))
    assert audit.pypi_release_date("pillow", "13.1.0") is None
    monkeypatch.setattr(audit.urllib.request, "urlopen", answer(503))
    with pytest.raises(audit.AuditError):
        audit.pypi_release_date("pillow", "13.1.0")


def test_nightly_audits_only_through_the_gate() -> None:
    """Both audit jobs call the gate, so no audit step has its own rule."""
    code = "\n".join(
        line
        for line in NIGHTLY.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    assert code.count("python scripts/audit_dependencies.py") == 3
    assert not re.search(r"(?m)^\s*(?:run:\s*)?pip-audit\b", code)
