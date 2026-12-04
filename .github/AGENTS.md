# .github/ — CI/CD Configuration

The workflow FILES are the authority; this inventory summarizes them. If they
disagree, the YAML wins — update this doc in the same change. `test-tiers.json`
(`ci.workflows`, `ci.budget_minutes_per_job`) lists the test workflows and their time budgets.

## Workflows

| File | Trigger | What It Does |
|------|---------|-------------|
| `workflows/pr.yml` | PR to main, push to `ci/**`, dispatch, `workflow_call` | Each tier once: `lint` (ruff format/check, the other `pre-commit` hooks over all files, full-tree gitleaks, the ruff hook SHA check, actionlint), `type-check` (mypy), `smoke` (the one pinned environment, python 3.10 + torch 2.13.0, where the byte goldens enforce; R0 PASSED floor; render and surface byte oracles; the shipped torch scorecard `--check`), `checks` (`scripts/checks/run_all.py`), `packaging` (wheel and sdist manifest tripwires), `backend-protocol` (one leg per preview backend: tf, jax, mlx, paddle, tinygrad, each on python 3.11 with its framework at the `FrameworkRequirement.pinned` version; runs the backend's marker suite with its executed-test floor, then `python -m tests.conformance.scorecard --backend B --check`; on a pull request a leg runs only when `scripts/backend_ci_changes.py` finds its backend or the shared backend surface in the diff, and otherwise reports success with its steps skipped). |
| `workflows/nightly.yml` | Cron + dispatch | `smoke-matrix` (every other supported torch/python row: the torch floors, canonical 2.8, newest admitted on 3.11-3.13, the `numpy2-boundary` row (python 3.11, torch 2.3.1, the latest NumPy 2), the randomized-order row, and the gating `forward` row: python 3.11, torch 2.15.0, no torchvision until a release pairs with 2.15), `tier` (the `not rare and not slow` tier in the 8 single-process `--tier-shard` file shards `test-tiers.json` declares, balanced by `tests/tiers/durations.csv` as `scripts/tier_durations.py shards` prints them), coverage floors, capture byte oracle, preview backends (every leg unconditionally, newest framework in the declared range, plus the networked ecosystem roster run with a weights cache, its scorecard uploaded as `ecosystem-scorecard-<backend>`), metadata gates, wheel double-build reproducibility and PEP 561 smoke, the `extended` packaging install sets (`packaging-extended-sets`/`packaging-extended-install`, mirroring pr.yml's packaging install legs), platform canary, HF band legs, LIT, bridges, peer recipes, Brain-Score, TransformerLens oracle, netron and Model Explorer vendor contracts, pip-audit, then `attest`. |
| `workflows/weekly.yml` | Weekly cron, monthly cron, dispatch | Slow and rare tiers, mutation margins, the rotating per-arm mutation campaign, hook-pin staleness, optimized-verdict identity, netron latest drift; the hosted large-graph rungs from the monthly cron or dispatch with `large_graphs`; then `attest`. |
| `workflows/release.yml` | PR to main, push of a `v*` tag, dispatch | Builds the reproducible wheel and sdist on every PR as a dry run, after `scripts/check_release_major.py` refuses an unapproved major version (every PR and tag). On a tag only: re-runs `pr.yml`, refuses a tag that disagrees with `pyproject.toml` and `torchlens/_vocab/_package_version.py` or is not on main, publishes to PyPI by trusted publishing and creates the GitHub Release. |
| `workflows/latest-torch.yml` | Daily dispatch on `wip/latest-torch` | Tests the newest Torch and torchvision pair on the CPU index and attests smoke, R0 and offline R1 results. |
| `workflows/resolve-ci-locks.yml` | Daily dispatch on the candidate branch | Resolves exact stable dependency constraints. The scheduler verifies the artifact and runs candidate Nightly, Weekly, large graphs and the normal landing gate before promotion. |

Executed-test floors: every leg that runs tests writes its junit and a
`legs.floor` line (`<junit> <floor> [skip fraction] [--min-passed N]
[--passed-ids FILE]`) into `$RUNNER_TEMP/junit`; a `tier:smoke` floor is half
the smoke count in `tests/tiers/collection.json`. Each workflow checks all of
them with one `scripts/check_ci_executed_tests.py --legs DIR` call (pr: at the
end of the smoke job and of each `backend-protocol` leg; nightly and weekly: the
`attest` job). `tests/test_backend_framework_pins.py` holds the preview legs'
install lines, markers and floors in lockstep with the protocol shells, the
pyproject extras and each other.

## CI must NEVER auto-commit (locked)

No workflow commits, pushes, tags or bumps a version. Lint is a pure gate: it
checks and fails; it never rewrites files.

## Release Pipeline

- A release is the maintainer's act: set the version in `pyproject.toml` and
  `torchlens/__init__.py`, merge to main, push the `vX.Y.Z` tag on that commit.
  Nothing in CI computes or bumps a version.
- The builder (`build` and the setuptools backend) installs hash-verified,
  wheels-only from `.github/workflows/release-requirements.txt`
  (`--require-hashes --only-binary :all:`).
- Artifacts are bit-reproducible (`SOURCE_DATE_EPOCH` from the tag commit;
  `scripts/normalize_sdist.py`); the nightly double-build gate attests both.
- PyPI: OIDC trusted publishing (no API tokens). The publish job holds only
  `contents: write` and `id-token: write`.

## Pinning & Permissions

- Every job that apt-installs Graphviz runs on `ubuntu-24.04` (Graphviz 2.42), never
  `ubuntu-latest`: the committed galleries and render goldens are byte-checked against one
  Graphviz release, and 26.04's Graphviz 14.1 also leaves neato out of the `graphviz`
  package. `tests/test_packaging_diet.py` enforces it; each install step probes neato.
- Third-party actions are SHA-pinned, including `pypa/gh-action-pypi-publish`.
- Pre-commit hook repos are SHA-pinned, including ruff-pre-commit (the one
  hook with `--fix` write access); the ruff version is lockstep-parsed by
  `tests/test_packaging_diet.py`.
- Every workflow declares `permissions: contents: read`; every checkout uses
  `persist-credentials: false`.

## Conventions

- Conventional commits: `fix(scope):`, `feat(scope):`, `chore(scope):`,
  `docs:`, `ci:`, `test:`. Commit types do not drive versions.

The monthly large-graph suite runs every rare case in a fresh process on a high-memory worker. The hosted Weekly job runs the rungs that fit its 16 GB runner. Both use the weekly large-graph lock and `scripts/run_large_graph_ladder.sh`. A changed large-graph lock must also pass the full worker suite before promotion.
