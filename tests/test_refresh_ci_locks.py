"""The daily lock refresh script against stubbed ``gh`` and ``git``.

``scripts/refresh_ci_locks.sh`` dispatches the resolver, then Nightly, Weekly
and the monthly Weekly selection on a candidate branch, and lands the candidate
only when every run ran on the candidate commit and concluded ``success``.
``gh run watch`` can exit nonzero on a transient GitHub API error while the run
itself goes on to pass, so the script must decide from the run's recorded
state. The stubs replay a scripted sequence of ``gh run view`` answers per run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "refresh_ci_locks.sh"
REPO = "johnmarktaylor91/torchlens"
BASE = "a" * 40
CANDIDATE = "c" * 40
OTHER = "d" * 40
RESOLVE, NIGHTLY, WEEKLY, MONTHLY = "101", "102", "103", "104"
BRANCH = f"wip/upstream-locks-{RESOLVE}"
BAD_GATEWAY = (
    "failed to get annotations: HTTP 502: Server Error "
    f"(https://api.github.com/repos/{REPO}/check-runs/1/annotations)"
)

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="the refresh script needs bash"
)

_GH_STUB = f"""
import json, os, sys
state = os.environ["STUB_STATE"]
args = sys.argv[1:]

def log(name, line):
    with open(os.path.join(state, name), "a") as handle:
        handle.write(line + "\\n")

def run_plan(run_id):
    plans = json.load(open(os.path.join(state, "plans.json")))
    return plans.get(run_id, {{}})

if args[:2] == ["run", "watch"]:
    run_id = args[2]
    log("watches", run_id)
    plan = run_plan(run_id)
    if plan.get("watch_error"):
        sys.exit(plan["watch_error"])
    sys.exit(0)
if args[:2] == ["run", "view"]:
    run_id = args[2]
    log("views", run_id)
    seen = open(os.path.join(state, "views")).read().split().count(run_id)
    answers = run_plan(run_id).get("views", [{{}}])
    answer = answers[min(seen, len(answers)) - 1]
    if "error" in answer:
        sys.exit(answer["error"])
    run = dict(status="completed", conclusion="success", headSha="{CANDIDATE}",
               headBranch="{BRANCH}", event="workflow_dispatch")
    if run_id == "{RESOLVE}":
        run.update(headSha="{BASE}", headBranch="wip/latest-torch")
    run.update(answer)
    # Stands in for the caller's --jq: the requested --json fields joined by
    # spaces, with an empty conclusion shown as "none" among several fields.
    values = [run[field] for field in args[args.index("--json") + 1].split(",")]
    if len(values) > 1:
        values = [value or "none" for value in values]
    print(" ".join(values))
    sys.exit(0)
assert args[0] == "api", args
endpoint = next(a for a in args[1:] if a.startswith("repos/"))
if endpoint.endswith("/git/ref/heads/main"):
    print(open(os.path.join(state, "main")).read().strip())
elif endpoint.endswith("/git/ref/heads/wip/latest-torch"):
    print("{BASE}")
elif endpoint.endswith("/dispatches"):
    log("dispatches", " ".join(args))
    print(100 + len(open(os.path.join(state, "dispatches")).readlines()))
elif "/artifacts?name=ci-locks" in endpoint:
    print("555")
elif endpoint.endswith("/artifacts/555/zip"):
    print("zip")
else:
    sys.exit("unexpected gh call: " + " ".join(args))
"""

_GIT_STUB = f"""
import os, sys
state = os.environ["STUB_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "git"), "a") as handle:
    handle.write(" ".join(args) + "\\n")
if args[:2] == ["worktree", "add"]:
    checker = os.path.join(args[4], "scripts", "verify_lock_artifact.py")
    os.makedirs(os.path.dirname(checker))
    open(checker, "w").write("")
elif args[:2] == ["diff", "--quiet"]:
    sys.exit(1)
elif args[:2] == ["diff", "--name-only"]:
    print("tools/ci_locks/locks/py310.txt")
elif args[0] == "rev-parse":
    print("{CANDIDATE}")
elif args[0] not in ("fetch", "commit", "push", "worktree", "merge-base", "update-ref"):
    sys.exit("unexpected git call: " + " ".join(args))
"""

_RECORDER = """
import os, sys
state = os.environ["STUB_STATE"]
name = os.path.basename(sys.argv[0])
with open(os.path.join(state, name), "a") as handle:
    handle.write(" ".join(sys.argv[1:]) + "\\n")
if name == "landing-push":
    open(os.path.join(state, "main"), "w").write(sys.argv[2] + "\\n")
"""


def _run(tmp_path: Path, plans: dict[str, dict[str, Any]]) -> subprocess.CompletedProcess[str]:
    """Run the refresh script with stubbed ``gh``, ``git`` and landing commands."""
    stubs = tmp_path / "bin"
    state = tmp_path / "state"
    trees = tmp_path / "trees"
    for folder in (stubs, state, trees):
        folder.mkdir()
    for name, body in (
        ("gh", _GH_STUB),
        ("git", _GIT_STUB),
        ("landing-check", _RECORDER),
        ("landing-push", _RECORDER),
        ("report-failure", _RECORDER),
    ):
        stub = stubs / name
        stub.write_text(f"#!{sys.executable}\n{body}")
        stub.chmod(0o755)
    (state / "main").write_text(BASE + "\n")
    (state / "views").write_text("")
    (state / "plans.json").write_text(json.dumps(plans))
    env = dict(os.environ)
    env.update(
        PATH=f"{stubs}{os.pathsep}{env.get('PATH', '')}",
        STUB_STATE=str(state),
        CI_LANDING_CHECK=str(stubs / "landing-check"),
        CI_LANDING_PUSH=str(stubs / "landing-push"),
        CI_REPORT_FAILURE=str(stubs / "report-failure"),
        CI_WORKTREE_ROOT=str(trees),
        REFRESH_CI_LOCKS_POLL_SECONDS="0",
    )
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _lines(tmp_path: Path, name: str) -> list[str]:
    """Return the lines a stub logged under ``name``."""
    log = tmp_path / "state" / name
    return log.read_text().splitlines() if log.exists() else []


def test_watch_error_mid_run_then_success_lands(tmp_path: Path) -> None:
    """A ``gh run watch`` API error does not fail a run that later concludes success."""
    plans = {
        WEEKLY: {
            "watch_error": BAD_GATEWAY,
            "views": [
                {"status": "in_progress", "conclusion": ""},
                {"error": "HTTP 502: Server Error"},
                {"status": "in_progress", "conclusion": ""},
                {},
            ],
        }
    }
    result = _run(tmp_path, plans)
    assert result.returncode == 0, result.stderr
    assert f"weekly.yml run {WEEKLY}: gh run watch exited nonzero" in result.stderr
    assert _lines(tmp_path, "views").count(WEEKLY) == 4
    assert _lines(tmp_path, "landing-check") == [
        f"{tmp_path}/trees/torchlens-upstream-locks-{RESOLVE} {BASE} {CANDIDATE}"
    ]
    assert _lines(tmp_path, "landing-push") == [f"{REPO} {CANDIDATE}"]
    assert _lines(tmp_path, "report-failure") == []
    assert f"push --delete https://github.com/{REPO}.git {BRANCH}" in _lines(tmp_path, "git")


def test_failed_conclusion_reports_and_does_not_land(tmp_path: Path) -> None:
    """A run that concludes ``failure`` is reported and blocks the landing."""
    result = _run(tmp_path, {NIGHTLY: {"views": [{"conclusion": "failure"}]}})
    assert result.returncode != 0
    assert f"nightly.yml run {NIGHTLY}: conclusion failure" in result.stderr
    assert f"candidate {CANDIDATE} on {BRANCH} failed a test run" in result.stderr
    assert _lines(tmp_path, "report-failure") == [f"nightly.yml {NIGHTLY}"]
    assert _lines(tmp_path, "landing-check") == []
    assert _lines(tmp_path, "landing-push") == []
    assert _lines(tmp_path, "watches") == [RESOLVE, NIGHTLY, WEEKLY, MONTHLY]


def test_identity_mismatch_fails(tmp_path: Path) -> None:
    """A successful run on another commit does not count as the candidate passing."""
    result = _run(tmp_path, {MONTHLY: {"views": [{"headSha": OTHER}]}})
    assert result.returncode != 0
    assert f"weekly.yml run {MONTHLY}: ran as '{OTHER} {BRANCH} workflow_dispatch'" in result.stderr
    assert _lines(tmp_path, "landing-check") == []
    assert _lines(tmp_path, "landing-push") == []
    assert _lines(tmp_path, "report-failure") == []


def test_gh_errors_past_budget_fail_closed(tmp_path: Path) -> None:
    """Ten consecutive ``gh run view`` errors fail the run with a message."""
    plans = {WEEKLY: {"watch_error": BAD_GATEWAY, "views": [{"error": "HTTP 502: Server Error"}]}}
    result = _run(tmp_path, plans)
    assert result.returncode != 0
    assert f"weekly.yml run {WEEKLY}: gh run view failed 10 times in a row; result unknown" in (
        result.stderr
    )
    assert _lines(tmp_path, "views").count(WEEKLY) == 10
    assert _lines(tmp_path, "landing-check") == []
    assert _lines(tmp_path, "landing-push") == []


def test_failed_resolver_stops_before_candidate(tmp_path: Path) -> None:
    """A failed resolver run is reported and no candidate branch is created."""
    result = _run(tmp_path, {RESOLVE: {"views": [{"conclusion": "cancelled"}]}})
    assert result.returncode != 0
    assert f"resolve-ci-locks.yml run {RESOLVE}: conclusion cancelled" in result.stderr
    assert _lines(tmp_path, "report-failure") == [f"resolve-ci-locks.yml {RESOLVE}"]
    assert _lines(tmp_path, "git") == []
