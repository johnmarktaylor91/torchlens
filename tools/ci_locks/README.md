# CI Dependency Locks

Generated exact per-leg constraints files for `.github/workflows/nightly.yml`
and `.github/workflows/weekly.yml`.

## Layout

- `manifest.toml`: single declarative source of truth mapping each lock ID to
  its Python version, target platform, index mode, extras, explicit packages,
  input constraint files, and consuming CI legs.
- `generate_locks.py`: offline verifier (`check`), live resolver (`resolve`),
  affected-leg diff detector (`diff`), and inventory query (`list-legs`).
- `locks/<lock_id>.txt`: deterministic, alphabetically sorted exact
  `package==version` constraints files passed via `-c` to `uv pip install`
  (and `pip install` in `wheel`).

## Common Commands

```bash
# Offline verification of lock headers, input digests, syntax, and workflow wiring:
python tools/ci_locks/generate_locks.py check

# Resolve newest compatible versions into a candidate directory and inspect affected legs:
python tools/ci_locks/generate_locks.py resolve --all --jobs 4 --out-dir /tmp/ci-locks-next
python tools/ci_locks/generate_locks.py diff --candidate-dir /tmp/ci-locks-next --json

# Regenerate committed locks in place:
python tools/ci_locks/generate_locks.py resolve --all --jobs 4
```

## Policy

- The separate `latest-torch.yml` workflow is intentionally excluded so it continues to
  test floating upstream torch, torchvision, transformers, and timm.
- Resolution-only metadata solvability checks (`metadata-gates` step 1 and
  `lit-real` step 1) remain unpinned so they test live resolver solvability.
- `wheel`'s builder step continues to use `.github/workflows/release-requirements.txt`
  with `--require-hashes` as the single builder pin authority.
- Weekly checks the last accepted Netron release. Its daily lock trial runs the same
  vendor parser tests against a new release before promotion.

## Daily refresh and failure handling

Each day the scheduler runs `scripts/dispatch_latest_torch.sh`. It advances
`wip/latest-torch` to the published main commit with a fast-forward push and
dispatches `latest-torch.yml` there. This preserves a red status, the failed
test logs, JUnit artifacts and executed-test floors for a failing canary.
The scheduled failure monitor routes that run to the project lead the same day.

The scheduler then runs `scripts/refresh_ci_locks.sh`. The resolver workflow
produces a complete candidate lock archive from that same commit. When versions
change, the coordinator tests the proposed files on a dedicated candidate branch
using Nightly, ordinary Weekly, and the hosted monthly graph selection
(`hosted_large_graphs=true`). The hosted selection runs ten cases. The
high-memory worker runs the full ladder before promotion when its dependency
lock changes. Weekly reports the name of each missing test receipt. A failed
test goes to the project lead with its run ID. The coordinator decides each
run from its recorded conclusion rather than the exit status of `gh run watch`,
retries transient GitHub errors up to ten times a minute apart, and prints the
workflow, run ID and reason for every failure. A successful candidate must also
pass the regular pre-landing gate and still be based on current main before the
landing command can promote it.

The released-Torch canary and the advisory upstream nightly CPU canary run
the same suite and executed-test floors on the candidate branch. The advisory
dispatch sets the `advisory` workflow input and records the actual torch and
torchvision build dates. Its result alerts the project owner independently
of lock promotion. The two dispatches may start minutes apart while a push
still runs its hooks, so the script holds a lock (waiting up to 15 minutes)
from reading the branch through dispatching, and skips the push when the
branch is already at the main commit.
