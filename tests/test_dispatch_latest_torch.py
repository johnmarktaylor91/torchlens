"""The daily latest-Torch dispatch script against stubbed ``gh`` and ``git``.

The release and advisory channels run ``scripts/dispatch_latest_torch.sh``
minutes apart against one candidate branch, and a push spends minutes in its
hooks. The stubs model the remote ref with a compare-and-swap push that sleeps
between reading and updating the ref, the way a real push reads the advertised
refs before its hooks run, so two unserialized runs reproduce the rejected
branch creation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dispatch_latest_torch.sh"
MAIN = "a" * 40
ANCESTOR = "b" * 40
DIVERGED = "c" * 40
CANDIDATE = "wip/latest-torch"
WORKFLOW = ".github/workflows/latest-torch.yml"

pytestmark = pytest.mark.skipif(
    shutil.which("flock") is None or shutil.which("bash") is None,
    reason="the dispatch script needs bash and flock",
)

_GH_STUB = f"""
import fcntl, os, sys
state = os.environ["STUB_STATE"]
args = sys.argv[1:]
endpoint = next(a for a in args[1:] if a.startswith("repos/"))
if endpoint.endswith("/git/ref/heads/main"):
    print("{MAIN}")
elif endpoint.endswith("/git/ref/heads/{CANDIDATE}"):
    path = os.path.join(state, "ref")
    if not os.path.exists(path):
        sys.exit("gh: Not Found (HTTP 404)")
    print(open(path).read().strip())
elif endpoint.endswith("/dispatches"):
    with open(os.path.join(state, "dispatch.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log = os.path.join(state, "dispatches")
        count = len(open(log).readlines()) if os.path.exists(log) else 0
        with open(log, "a") as handle:
            handle.write(" ".join(args) + "\\n")
    print(1000 + count)
elif "/actions/runs/" in endpoint:
    print("{MAIN} {CANDIDATE} workflow_dispatch {WORKFLOW}")
else:
    sys.exit("unexpected gh call: " + " ".join(args))
"""

_GIT_STUB = f"""
import fcntl, os, sys, time
state = os.environ["STUB_STATE"]
args = sys.argv[1:]
ref_path = os.path.join(state, "ref")

def read_ref():
    return open(ref_path).read().strip() if os.path.exists(ref_path) else None

if args[0] in ("fetch", "cat-file"):
    sys.exit(0)
if args[0] == "ls-remote":
    sha = read_ref()
    if sha:
        print(sha + "\\trefs/heads/{CANDIDATE}")
    sys.exit(0)
if args[0] == "push":
    sha, _, ref = args[2].partition(":")
    assert ref == "refs/heads/{CANDIDATE}", args
    advertised = read_ref()
    with open(os.path.join(state, "pushes"), "a") as handle:
        handle.write(sha + "\\n")
    if advertised == sha:
        print("Everything up-to-date")
        sys.exit(0)
    time.sleep(float(os.environ["STUB_PUSH_SECONDS"]))
    if advertised not in (None, "{ANCESTOR}"):
        sys.exit(" ! [rejected] " + sha + " -> {CANDIDATE} (non-fast-forward)")
    with open(os.path.join(state, "ref.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read_ref() != advertised:
            sys.exit(" ! [remote rejected] cannot lock ref 'refs/heads/{CANDIDATE}'")
        with open(ref_path, "w") as handle:
            handle.write(sha + "\\n")
    sys.exit(0)
sys.exit("unexpected git call: " + " ".join(args))
"""


def _environment(tmp_path: Path, ref: str | None, push_seconds: float = 1.0) -> dict[str, str]:
    """Return an environment whose ``gh`` and ``git`` are the stubs above."""
    stubs = tmp_path / "bin"
    state = tmp_path / "state"
    runtime = tmp_path / "runtime"
    for folder in (stubs, state, runtime):
        folder.mkdir()
    for name, body in (("gh", _GH_STUB), ("git", _GIT_STUB)):
        stub = stubs / name
        stub.write_text(f"#!{sys.executable}\n{body}")
        stub.chmod(0o755)
    if ref is not None:
        (state / "ref").write_text(ref + "\n")
    env = dict(os.environ)
    env.update(
        PATH=f"{stubs}{os.pathsep}{env.get('PATH', '')}",
        STUB_STATE=str(state),
        STUB_PUSH_SECONDS=str(push_seconds),
        XDG_RUNTIME_DIR=str(runtime),
    )
    return env


def _run(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    """Run the dispatch script with ``args`` under ``env``."""
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _dispatches(tmp_path: Path) -> list[str]:
    """Return the dispatch requests the ``gh`` stub received."""
    log = tmp_path / "state" / "dispatches"
    return log.read_text().splitlines() if log.exists() else []


def test_concurrent_channels_both_dispatch(tmp_path: Path) -> None:
    """Release and advisory runs started together both push or skip, then dispatch."""
    env = _environment(tmp_path, ref=None)
    results: dict[str, subprocess.CompletedProcess[str]] = {}

    def run(channel: str) -> None:
        results[channel] = _run(env, channel)

    threads = [threading.Thread(target=run, args=(channel,)) for channel in ("release", "advisory")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for channel, result in results.items():
        assert result.returncode == 0, (channel, result.stdout, result.stderr)
        assert f"accepted on {CANDIDATE} at {MAIN}" in result.stdout
    assert (tmp_path / "state" / "ref").read_text().strip() == MAIN
    assert (tmp_path / "state" / "pushes").read_text().split() == [MAIN]
    assert sum("push skipped" in result.stdout for result in results.values()) == 1
    dispatches = _dispatches(tmp_path)
    assert len(dispatches) == 2
    assert sum("inputs[advisory]=true" in request for request in dispatches) == 1


def test_fast_forward_updates_and_dispatches(tmp_path: Path) -> None:
    """A branch behind main is fast-forwarded and the canary dispatched."""
    env = _environment(tmp_path, ref=ANCESTOR, push_seconds=0)
    result = _run(env, "release")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "state" / "ref").read_text().strip() == MAIN
    assert len(_dispatches(tmp_path)) == 1


def test_diverged_branch_fails_without_dispatch(tmp_path: Path) -> None:
    """A branch that main cannot fast-forward still fails the run."""
    env = _environment(tmp_path, ref=DIVERGED, push_seconds=0)
    result = _run(env, "advisory")
    assert result.returncode != 0
    assert "non-fast-forward" in result.stderr
    assert (tmp_path / "state" / "ref").read_text().strip() == DIVERGED
    assert _dispatches(tmp_path) == []


def test_lock_timeout_fails_without_dispatch(tmp_path: Path) -> None:
    """A run that cannot get the lock in time fails with a message and no dispatch."""
    env = _environment(tmp_path, ref=None, push_seconds=0)
    env["LATEST_TORCH_LOCK_WAIT"] = "0"
    lock = tmp_path / "runtime" / "torchlens-latest-torch.lock"
    holding = ["flock", str(lock), "sh", "-c", "echo held; exec sleep 30"]
    with subprocess.Popen(holding, stdout=subprocess.PIPE, text=True) as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "held"
            result = _run(env, "release")
        finally:
            holder.kill()
    assert result.returncode != 0
    assert "run not dispatched" in result.stderr
    assert _dispatches(tmp_path) == []
