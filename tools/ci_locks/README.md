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
- `weekly.yml`'s `netron-latest-drift` pins its base test environment while
  excluding `netron` from its lock so the drift canary continues to track
  newest `netron`.
