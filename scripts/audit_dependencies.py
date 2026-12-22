"""Run pip-audit and fail on every advisory that an upgrade can clear.

pip-audit exits 1 for any advisory, including one that no published release
fixes. That turns the nightly audit red with nothing to change in this
repository, and the per-advisory waivers written to silence it outlive the
fix. This gate applies one rule to every advisory instead:

* A published release newer than the audited version fixes it: FAIL, once that
  release has been out for ``GRACE_DAYS``. Until then it is a warning, which
  gives the daily lock update time to install the release.
* No published release newer than the audited version fixes it: WARN. The same
  advisory becomes a failure by itself after a fixed release ships.

Everything else fails closed: a pip-audit crash, unreadable or empty output, an
exit status that contradicts the report, or a PyPI lookup that does not answer.

Arguments are passed to pip-audit unchanged::

    python scripts/audit_dependencies.py
    python scripts/audit_dependencies.py -r requirements.txt --disable-pip
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from packaging.version import Version

GRACE_DAYS = 14
LOOKUP_ATTEMPTS = 4
LOOKUP_TIMEOUT_SECONDS = 30

ReleaseDate = Callable[[str, str], "datetime | None"]


class AuditError(RuntimeError):
    """The audit gave no trustworthy verdict."""


@dataclass(frozen=True)
class Finding:
    """One advisory against one audited package, with its verdict."""

    package: str
    version: str
    advisory: str
    blocking: bool
    reason: str

    def __str__(self) -> str:
        """Return the one-line report form."""
        return f"{self.package} {self.version}: {self.advisory}: {self.reason}"


def run_pip_audit(arguments: Sequence[str]) -> dict[str, Any]:
    """Return pip-audit's JSON report for ``arguments``.

    Raises
    ------
    AuditError
        If pip-audit crashed or its exit status contradicts its report.
    """
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "audit.json"
        command = ["pip-audit", *arguments, "--format", "json", "--output", str(output)]
        status = subprocess.run(command, check=False).returncode
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise AuditError(f"pip-audit exited {status} without a readable report") from error
    dependencies = report.get("dependencies") if isinstance(report, dict) else None
    if not dependencies:
        raise AuditError(f"pip-audit exited {status} and audited no packages")
    found = any(dependency.get("vulns") for dependency in dependencies)
    if status != int(found):
        raise AuditError(f"pip-audit exited {status} but its report has advisories={found}")
    return report


def pypi_release_date(package: str, version: str) -> datetime | None:
    """Return when ``version`` was uploaded to PyPI, or None if it is not installable.

    A version that PyPI does not have, or whose files are all yanked, is not
    installable.

    Raises
    ------
    AuditError
        If PyPI does not answer after ``LOOKUP_ATTEMPTS`` tries.
    """
    path = "/".join(urllib.parse.quote(part, safe="") for part in (package, version))
    url = f"https://pypi.org/pypi/{path}/json"
    for attempt in range(1, LOOKUP_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=LOOKUP_TIMEOUT_SECONDS) as response:
                files = json.load(response)["urls"]
            break
        except (OSError, ValueError, KeyError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 404:
                return None
            if attempt == LOOKUP_ATTEMPTS:
                raise AuditError(f"PyPI lookup failed for {package} {version}: {error}") from error
            time.sleep(2**attempt)
    uploads = [
        datetime.fromisoformat(file["upload_time_iso_8601"].replace("Z", "+00:00"))
        for file in files
        if not file["yanked"]
    ]
    return min(uploads, default=None)


def judge(
    package: str,
    version: str,
    advisory: dict[str, Any],
    release_date: ReleaseDate,
    now: datetime,
) -> Finding:
    """Decide whether one advisory blocks, from its newer published fixes."""
    label = ", ".join([advisory["id"], *advisory.get("aliases", [])])
    newer = [
        fix
        for fix in advisory["fix_versions"]
        if Version(fix) > Version(version) and not Version(fix).is_prerelease
    ]
    published = {fix: date for fix in newer if (date := release_date(package, fix)) is not None}
    if not published:
        return Finding(package, version, label, False, "no newer release fixes it yet")
    fix = min(published, key=lambda candidate: published[candidate])
    deadline = published[fix] + timedelta(days=GRACE_DAYS)
    reason = f"fixed in {fix}, published {published[fix]:%Y-%m-%d}"
    if now < deadline:
        return Finding(package, version, label, False, f"{reason}; blocks from {deadline:%Y-%m-%d}")
    return Finding(package, version, label, True, f"{reason}; upgrade to it")


def judge_report(report: dict[str, Any], release_date: ReleaseDate, now: datetime) -> list[Finding]:
    """Return one finding per advisory in a pip-audit JSON report."""
    return [
        judge(dependency["name"], dependency["version"], advisory, release_date, now)
        for dependency in report["dependencies"]
        for advisory in dependency.get("vulns", [])
    ]


def publish(report: dict[str, Any], findings: Sequence[Finding]) -> None:
    """Print the verdicts as workflow annotations and add them to the job summary."""
    for dependency in report["dependencies"]:
        if "skip_reason" in dependency:
            print(f"not audited: {dependency['name']}: {dependency['skip_reason']}")
    for finding in findings:
        print(f"::{'error' if finding.blocking else 'warning'} title=Dependency audit::{finding}")
    blocking = sum(finding.blocking for finding in findings)
    print(f"{blocking} blocking, {len(findings) - blocking} waiting on a release")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and findings:
        rows = [f"- {'BLOCKING' if f.blocking else 'waiting'}: {f}" for f in findings]
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(["### Dependency audit", "", *rows, ""]))


def main(arguments: Sequence[str]) -> int:
    """Audit, report and return 0 (clear), 1 (blocking advisory) or 2 (no verdict)."""
    try:
        report = run_pip_audit(arguments)
        findings = judge_report(report, pypi_release_date, datetime.now(timezone.utc))
    except AuditError as error:
        print(f"::error title=Dependency audit::{error}")
        return 2
    publish(report, findings)
    return int(any(finding.blocking for finding in findings))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
