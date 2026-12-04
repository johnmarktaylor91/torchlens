"""Generate, verify, refresh, and diff exact CI dependency locks.

Reads ``tools/ci_locks/manifest.toml`` (plus ``tools/packaging/matrix.toml`` for
extended packaging sets) and manages per-leg exact constraints files under
``tools/ci_locks/locks/<lock_id>.txt`` used by ``.github/workflows/nightly.yml``
and ``.github/workflows/weekly.yml``.

Usage::

    python tools/ci_locks/generate_locks.py check
    python tools/ci_locks/generate_locks.py resolve --all --jobs 4
    python tools/ci_locks/generate_locks.py resolve --lock coverage-py311
    python tools/ci_locks/generate_locks.py diff --candidate-dir /tmp/new-locks --json
    python tools/ci_locks/generate_locks.py list-legs --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from lock_manifest import (
    EXACT_PIN_RE,
    LOCK_REF_RE,
    LOCKS_DIR,
    MANIFEST_PATH,
    REPO_ROOT,
    SELF_PACKAGE,
    WORKFLOWS_DIR,
    LockManifestError,
    LockSpec,
    ManifestData,
    _load_toml,
    canonicalize_name,
    compute_inputs_digest,
    load_manifest,
)


def _darwin_marker_env(python_version: str) -> dict[str, str]:
    """PEP 508 marker environment for macOS 15 Apple Silicon (arm64)."""

    return {
        "os_name": "posix",
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "arm64",
        "implementation_name": "cpython",
        "python_version": python_version,
        "python_full_version": f"{python_version}.0",
    }


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


def _eval_marker_stdlib(marker_text: str, env: dict[str, str]) -> bool:
    """Minimal stdlib PEP 508 marker evaluator for ``uv --universal`` output."""

    import ast

    expr = ast.parse(marker_text, mode="eval").body
    version_keys = {"python_version", "python_full_version", "implementation_version"}

    def _val(node: ast.AST) -> tuple[str, bool]:
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id], node.id in version_keys
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value, False
        raise ValueError(f"unsupported PEP 508 marker atom: {ast.dump(node)}")

    def _eval(node: ast.AST) -> bool:
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_eval(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_eval(v) for v in node.values)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            lv, l_is_ver = _val(node.left)
            rv, r_is_ver = _val(node.comparators[0])
            op = node.ops[0]
            lhs: Any = _version_tuple(lv) if (l_is_ver or r_is_ver) else lv
            rhs: Any = _version_tuple(rv) if (l_is_ver or r_is_ver) else rv
            if isinstance(op, ast.Eq):
                return bool(lhs == rhs)
            if isinstance(op, ast.NotEq):
                return bool(lhs != rhs)
            if isinstance(op, ast.Lt):
                return bool(lhs < rhs)
            if isinstance(op, ast.LtE):
                return bool(lhs <= rhs)
            if isinstance(op, ast.Gt):
                return bool(lhs > rhs)
            if isinstance(op, ast.GtE):
                return bool(lhs >= rhs)
            if isinstance(op, ast.In):
                return str(lv) in str(rv)
            if isinstance(op, ast.NotIn):
                return str(lv) not in str(rv)
        raise ValueError(f"unsupported PEP 508 marker expression: {marker_text!r}")

    return _eval(expr)


def _marker_matches(marker_text: str, env: dict[str, str]) -> bool:
    """Evaluate a PEP 508 environment marker against ``env``."""

    try:
        from packaging.markers import Marker
    except ModuleNotFoundError:
        return _eval_marker_stdlib(marker_text, env)
    return bool(Marker(marker_text).evaluate(env))


def _parse_compiled_pins(
    raw_output: str,
    exclude_packages: frozenset[str],
    marker_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Parse ``uv pip compile`` output into ``{canonical_name: version}`` and direct URLs."""

    pins: dict[str, str] = {}
    direct_urls: list[str] = []
    for raw_line in raw_output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-e "):
            continue
        if line.startswith(("--", "-")):
            continue
        # Strip inline comments if any.
        line = line.split(" #", 1)[0].strip()
        if ";" in line:
            req_part, marker_part = line.split(";", 1)
            if marker_env is not None and not _marker_matches(marker_part.strip(), marker_env):
                continue
            line = req_part.strip()
        if " @ " in line:
            pkg_name = canonicalize_name(line.split(" @ ", 1)[0].strip())
            if pkg_name == SELF_PACKAGE or pkg_name in exclude_packages:
                continue
            direct_urls.append(line)
            continue
        match = EXACT_PIN_RE.match(line)
        if not match:
            raise ValueError(f"unexpected non-exact requirement from uv pip compile: {line!r}")
        pkg = canonicalize_name(match.group(1))
        ver = match.group(2)
        if pkg == SELF_PACKAGE or pkg in exclude_packages:
            continue
        if pkg in pins and pins[pkg] != ver:
            raise ValueError(f"conflicting versions for {pkg}: {pins[pkg]} vs {ver}")
        pins[pkg] = ver
    return pins, sorted(set(direct_urls))


def render_lock_file(
    spec: LockSpec,
    inputs_digest: str,
    pins: dict[str, str],
    direct_urls: list[str],
) -> str:
    """Format a deterministic exact constraints file for ``spec``."""

    lines = [
        "# Generated by tools/ci_locks/generate_locks.py from tools/ci_locks/manifest.toml.",
        "# Do not edit by hand; regenerate with `python tools/ci_locks/generate_locks.py resolve`.",
        f"# lock: {spec.lock_id}",
        f"# python: {spec.python}",
        f"# platform: {spec.platform}",
        f"# index-mode: {spec.index_mode}",
        f"# inputs-sha256: {inputs_digest}",
    ]
    for url_spec in direct_urls:
        lines.append(f"# direct-url-in-workflow: {url_spec}")
    for no_deps in spec.no_deps_packages:
        lines.append(f"# no-deps-in-workflow: {no_deps}")
    for pkg in sorted(pins):
        lines.append(f"{pkg}=={pins[pkg]}")
    return "\n".join(lines) + "\n"


def resolve_one_lock(
    spec: LockSpec,
    manifest: ManifestData,
    pyproject: dict[str, Any],
    out_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    exclude_newer: str | None = None,
    uv_bin: str = "uv",
) -> tuple[str, dict[str, str]]:
    """Run ``uv pip compile`` for ``spec`` and write ``out_dir / f'{spec.lock_id}.txt'``."""

    req_lines: list[str] = []
    if spec.include_project:
        project_ref = str(repo_root.resolve())
        if spec.extras:
            req_lines.append(f"-e {project_ref}[{','.join(spec.extras)}]")
        else:
            req_lines.append(f"-e {project_ref}")
    req_lines.extend(spec.packages)

    with tempfile.TemporaryDirectory(prefix=f"ci-lock-{spec.lock_id}-") as tmp:
        req_in = Path(tmp) / "requirements.in"
        req_in.write_text("\n".join(req_lines) + "\n", encoding="utf-8")

        # uv's `--python-platform aarch64-apple-darwin` targets macosx_13_0_arm64,
        # which rejects torch>=2.13 macosx_14_0_arm64 wheels needed on macos-15.
        # Resolving universally and evaluating PEP 508 markers for darwin/arm64
        # reproduces the exact macos-15 lock cross-platform from Linux or macOS.
        use_universal_darwin = spec.platform == "aarch64-apple-darwin"
        cmd = [
            uv_bin,
            "pip",
            "compile",
            str(req_in),
            "--python-version",
            spec.python,
            "--no-header",
            "--no-annotate",
            "--no-emit-package",
            SELF_PACKAGE,
        ]
        if use_universal_darwin:
            cmd.append("--universal")
        else:
            cmd.extend(["--python-platform", spec.platform])
        if spec.index_mode == "cpu":
            cmd.extend(
                [
                    "--index-url",
                    manifest.cpu_index_url,
                    "--extra-index-url",
                    manifest.pypi_index_url,
                    "--index-strategy",
                    "unsafe-best-match",
                ]
            )
        elif spec.index_mode == "uv_torch_cpu":
            cmd.extend(["--torch-backend", "cpu"])
        elif spec.index_mode == "pypi":
            cmd.extend(["--index-url", manifest.pypi_index_url])

        if spec.resolution is not None:
            cmd.extend(["--resolution", spec.resolution])
        for rel in spec.constraints:
            cmd.extend(["-c", str(repo_root / rel)])
        if spec.base_lock is not None:
            base_file = out_dir / f"{spec.base_lock}.txt"
            if not base_file.is_file():
                raise FileNotFoundError(
                    f"base_lock {spec.base_lock!r} not found at {base_file} for {spec.lock_id!r}"
                )
            cmd.extend(["-c", str(base_file)])
        for excl in spec.exclude_packages:
            cmd.extend(["--no-emit-package", excl])
        if exclude_newer:
            cmd.extend(["--exclude-newer", exclude_newer])

        env = {k: v for k, v in os.environ.items() if k not in {"UV_CONSTRAINT", "PIP_CONSTRAINT"}}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"uv pip compile failed for {spec.lock_id} (rc={proc.returncode}):\n"
                f"cmd: {' '.join(cmd)}\n"
                f"stderr:\n{proc.stderr.strip()}"
            )

    marker_env = _darwin_marker_env(spec.python) if use_universal_darwin else None
    pins, direct_urls = _parse_compiled_pins(
        proc.stdout, frozenset(spec.exclude_packages), marker_env=marker_env
    )
    digest = compute_inputs_digest(spec, manifest, pyproject, repo_root)
    content = render_lock_file(spec, digest, pins, direct_urls)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{spec.lock_id}.txt").write_text(content, encoding="utf-8")
    return spec.lock_id, pins


def parse_lock_file(path: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Parse an existing lock file into ``(headers, pins, syntax_errors)``."""

    headers: dict[str, str] = {}
    pins: dict[str, str] = {}
    errors: list[str] = []
    ordered_keys: list[str] = []

    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                key, _, value = body.partition(":")
                key = key.strip()
                if key in {"lock", "python", "platform", "index-mode", "inputs-sha256"}:
                    headers[key] = value.strip()
            continue
        match = EXACT_PIN_RE.match(line)
        if not match:
            errors.append(f"{path.name}:{lineno}: non-exact pin {line!r}")
            continue
        pkg = canonicalize_name(match.group(1))
        ver = match.group(2)
        if pkg != match.group(1):
            errors.append(f"{path.name}:{lineno}: non-canonical name {match.group(1)!r} -> {pkg}")
        if pkg == SELF_PACKAGE:
            errors.append(f"{path.name}:{lineno}: self-package {SELF_PACKAGE!r} must not be pinned")
        if pkg in pins:
            errors.append(f"{path.name}:{lineno}: duplicate pin for {pkg!r}")
        pins[pkg] = ver
        ordered_keys.append(pkg)

    if ordered_keys != sorted(ordered_keys):
        errors.append(f"{path.name}: pins are not sorted alphabetically")
    return headers, pins, errors


def _workflow_lock_references(workflow_path: Path, manifest: ManifestData) -> set[str]:
    """Return lock IDs referenced by ``workflow_path``, expanding known matrix templates."""

    text = workflow_path.read_text(encoding="utf-8")
    refs: set[str] = set()
    for match in LOCK_REF_RE.finditer(text):
        token = match.group(1)
        if "${{" not in token:
            refs.add(token)
        elif token == "packaging-ext-${{ matrix.set }}":
            refs.update(
                f"packaging-ext-{leg.matrix['set']}"
                for spec in manifest.locks.values()
                for leg in spec.legs
                if leg.workflow == workflow_path.name and leg.env == "clean-venv"
            )
    return refs


def check_locks(
    manifest: ManifestData,
    pyproject: dict[str, Any],
    locks_dir: Path = LOCKS_DIR,
    repo_root: Path = REPO_ROOT,
    workflows_dir: Path = WORKFLOWS_DIR,
) -> list[str]:
    """Validate all lock files, input digests, and workflow references offline."""

    problems: list[str] = []
    expected_files = {f"{lock_id}.txt" for lock_id in manifest.locks}
    actual_files = {p.name for p in locks_dir.glob("*.txt")} if locks_dir.is_dir() else set()

    for missing in sorted(expected_files - actual_files):
        problems.append(f"missing lock file: {locks_dir / missing}")
    for orphan in sorted(actual_files - expected_files):
        problems.append(f"orphan lock file not in manifest: {locks_dir / orphan}")

    for lock_id, spec in sorted(manifest.locks.items()):
        path = locks_dir / f"{lock_id}.txt"
        if not path.is_file():
            continue
        headers, pins, syntax_errors = parse_lock_file(path)
        problems.extend(syntax_errors)
        if not pins:
            problems.append(f"{path.name}: lock file contains zero pins")
        expected_digest = compute_inputs_digest(spec, manifest, pyproject, repo_root)
        for field, expected_val in (
            ("lock", lock_id),
            ("python", spec.python),
            ("platform", spec.platform),
            ("index-mode", spec.index_mode),
            ("inputs-sha256", expected_digest),
        ):
            actual_val = headers.get(field)
            if actual_val != expected_val:
                problems.append(
                    f"{path.name}: header {field!r} mismatch (found {actual_val!r}, "
                    f"expected {expected_val!r}); regenerate lock"
                )
        for excl in spec.exclude_packages:
            if excl in pins:
                problems.append(f"{path.name}: excluded package {excl!r} appears in lock")

    workflow_refs: dict[str, set[str]] = {}
    for wf_name in ("nightly.yml", "weekly.yml"):
        wf_path = workflows_dir / wf_name
        if not wf_path.is_file():
            problems.append(f"workflow missing: {wf_path}")
            continue
        refs = _workflow_lock_references(wf_path, manifest)
        workflow_refs[wf_name] = refs
        unknown_refs = sorted(refs - set(manifest.locks))
        for unk in unknown_refs:
            problems.append(f"{wf_name}: references undeclared lock {unk!r}")

    for lock_id, spec in sorted(manifest.locks.items()):
        if not spec.wired:
            continue
        for wf_name in sorted({leg.workflow for leg in spec.legs}):
            if lock_id not in workflow_refs.get(wf_name, set()):
                problems.append(f"{wf_name}: wired lock {lock_id!r} is not referenced")

    return problems


def _read_lock_dir_pins(directory: Path, lock_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for lock_id in lock_ids:
        path = directory / f"{lock_id}.txt"
        if path.is_file():
            _, pins, _ = parse_lock_file(path)
            result[lock_id] = pins
        else:
            result[lock_id] = {}
    return result


def _read_git_lock_pins(
    git_ref: str, repo_root: Path, locks_rel: str, lock_ids: Iterable[str]
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for lock_id in lock_ids:
        spec = f"{git_ref}:{locks_rel}/{lock_id}.txt"
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", spec],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            result[lock_id] = {}
            continue
        pins: dict[str, str] = {}
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = EXACT_PIN_RE.match(line)
            if match:
                pins[canonicalize_name(match.group(1))] = match.group(2)
        result[lock_id] = pins
    return result


def compute_diff_report(
    manifest: ManifestData,
    base_pins: dict[str, dict[str, str]],
    candidate_pins: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compare ``base_pins`` vs ``candidate_pins`` and enumerate affected legs."""

    changed_locks: list[str] = []
    deltas: dict[str, dict[str, dict[str, str | None]]] = {}
    affected_legs: list[dict[str, Any]] = []
    seen_leg_keys: set[str] = set()

    for lock_id, spec in sorted(manifest.locks.items()):
        old = base_pins.get(lock_id, {})
        new = candidate_pins.get(lock_id, {})
        if old == new:
            continue
        changed_locks.append(lock_id)
        pkg_diff: dict[str, dict[str, str | None]] = {}
        for pkg in sorted(set(old) | set(new)):
            if old.get(pkg) != new.get(pkg):
                pkg_diff[pkg] = {"old": old.get(pkg), "new": new.get(pkg)}
        deltas[lock_id] = pkg_diff
        for leg in spec.legs:
            entry = leg.to_dict()
            entry["lock"] = lock_id
            entry["wired"] = spec.wired
            key = json.dumps(entry, sort_keys=True)
            if key not in seen_leg_keys:
                seen_leg_keys.add(key)
                affected_legs.append(entry)

    affected_workflows = sorted({leg["workflow"] for leg in affected_legs if leg["wired"]})
    affected_jobs = sorted({f"{leg['workflow']}:{leg['job']}" for leg in affected_legs})
    return {
        "has_changes": bool(changed_locks),
        "changed_lock_count": len(changed_locks),
        "changed_locks": changed_locks,
        "affected_workflows": affected_workflows,
        "affected_jobs": affected_jobs,
        "affected_legs": affected_legs,
        "deltas": deltas,
    }


def _topological_waves(locks: dict[str, LockSpec], selected: set[str]) -> list[list[LockSpec]]:
    """Group ``selected`` locks into dependency waves so base locks compile first."""

    expanded = set(selected)
    for lock_id in list(selected):
        curr = locks[lock_id].base_lock
        while curr is not None:
            expanded.add(curr)
            curr = locks[curr].base_lock

    remaining = set(expanded)
    done: set[str] = set()
    waves: list[list[LockSpec]] = []
    while remaining:
        ready = sorted(
            lock_id
            for lock_id in remaining
            if locks[lock_id].base_lock is None or locks[lock_id].base_lock in done
        )
        if not ready:
            raise LockManifestError(f"cannot order locks: {sorted(remaining)}")
        waves.append([locks[lock_id] for lock_id in ready])
        done.update(ready)
        remaining.difference_update(ready)
    return waves


def _cmd_resolve(
    args: argparse.Namespace, manifest: ManifestData, pyproject: dict[str, Any]
) -> int:
    if args.lock:
        unknown = sorted(set(args.lock) - set(manifest.locks))
        if unknown:
            print(f"unknown lock(s): {unknown}", file=sys.stderr)
            return 2
        selected = set(args.lock)
    elif args.workflow:
        selected = {
            lock_id
            for lock_id, spec in manifest.locks.items()
            if any(leg.workflow == args.workflow for leg in spec.legs)
        }
    else:
        selected = set(manifest.locks)
    if args.wired_only:
        selected = {lock_id for lock_id in selected if manifest.locks[lock_id].wired}

    waves = _topological_waves(manifest.locks, selected)
    total = sum(len(wave) for wave in waves)
    completed = 0
    failures: list[tuple[str, str]] = []

    for wave in waves:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {
                pool.submit(
                    resolve_one_lock,
                    spec,
                    manifest,
                    pyproject,
                    args.out_dir,
                    repo_root=args.repo,
                    exclude_newer=args.exclude_newer,
                    uv_bin=args.uv,
                ): spec.lock_id
                for spec in wave
            }
            for fut in as_completed(futures):
                lock_id = futures[fut]
                try:
                    _, pins = fut.result()
                    completed += 1
                    print(f"[{completed}/{total}] resolved {lock_id} ({len(pins)} packages)")
                except Exception as exc:  # noqa: BLE001
                    failures.append((lock_id, str(exc)))
                    print(f"[FAIL] {lock_id}: {exc}", file=sys.stderr)
        if failures:
            break

    if failures:
        print(f"{len(failures)} lock resolution(s) failed.", file=sys.stderr)
        return 1
    return 0


def _cmd_check(args: argparse.Namespace, manifest: ManifestData, pyproject: dict[str, Any]) -> int:
    problems = check_locks(
        manifest,
        pyproject,
        locks_dir=args.locks_dir,
        repo_root=args.repo,
        workflows_dir=args.repo / ".github" / "workflows",
    )
    for item in problems:
        print(f"ERROR: {item}", file=sys.stderr)
    if problems:
        print(f"ci-locks check failed with {len(problems)} problem(s).", file=sys.stderr)
        return 1
    wired_count = sum(1 for spec in manifest.locks.values() if spec.wired)
    print(
        f"ci-locks check OK: {len(manifest.locks)} locks verified "
        f"({wired_count} wired, {len(manifest.locks) - wired_count} staging/unwired)."
    )
    return 0


def _cmd_diff(args: argparse.Namespace, manifest: ManifestData) -> int:
    lock_ids = sorted(manifest.locks)
    if args.git_base:
        locks_rel = args.base_dir.resolve().relative_to(args.repo.resolve()).as_posix()
        base_pins = _read_git_lock_pins(args.git_base, args.repo, locks_rel, lock_ids)
    else:
        base_pins = _read_lock_dir_pins(args.base_dir, lock_ids)
    cand_dir = args.candidate_dir or args.base_dir
    candidate_pins = _read_lock_dir_pins(cand_dir, lock_ids)
    report = compute_diff_report(manifest, base_pins, candidate_pins)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if not report["has_changes"]:
            print("No lock changes detected.")
        else:
            print(
                f"Changed locks ({report['changed_lock_count']}): "
                f"{', '.join(report['changed_locks'])}"
            )
            print(f"Affected jobs ({len(report['affected_jobs'])}):")
            for job in report["affected_jobs"]:
                print(f"  - {job}")
            for lock_id, pkg_diff in report["deltas"].items():
                print(f"\n[{lock_id}] ({len(pkg_diff)} package change(s)):")
                for pkg, change in pkg_diff.items():
                    print(f"  {pkg}: {change['old'] or '(none)'} -> {change['new'] or '(removed)'}")
    if args.exit_code and report["has_changes"]:
        return 2
    return 0


def _cmd_list_legs(args: argparse.Namespace, manifest: ManifestData) -> int:
    payload = {
        "locks": {
            lock_id: {
                "file": f"tools/ci_locks/locks/{lock_id}.txt",
                "python": spec.python,
                "platform": spec.platform,
                "index_mode": spec.index_mode,
                "wired": spec.wired,
                "legs": [leg.to_dict() for leg in spec.legs],
            }
            for lock_id, spec in sorted(manifest.locks.items())
            if not args.lock or lock_id in set(args.lock)
        },
        "unpinned": list(manifest.unpinned),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for lock_id, info in payload["locks"].items():
            status = "wired" if info["wired"] else "ready-unwired"
            legs_str = ", ".join(f"{leg['workflow']}:{leg['job']}" for leg in info["legs"])
            print(f"{lock_id:38s} py{info['python']} [{status:13s}] -> {legs_str}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--check", action="store_true", help="shorthand for `check` subcommand")

    sub = parser.add_subparsers(dest="command")

    p_check = sub.add_parser("check", help="offline verification of locks and workflow wiring")
    p_check.add_argument("--locks-dir", type=Path, default=LOCKS_DIR)

    p_res = sub.add_parser("resolve", help="resolve newest compatible versions via uv pip compile")
    p_res.add_argument("--all", action="store_true", help="resolve every declared lock (default)")
    p_res.add_argument("--lock", action="append", default=[], help="specific lock ID to resolve")
    p_res.add_argument("--workflow", choices=("nightly.yml", "weekly.yml"), default=None)
    p_res.add_argument("--wired-only", action="store_true", help="only resolve wired locks")
    p_res.add_argument(
        "--exclude-newer", default=None, help="RFC 3339 cutoff for reproducible pins"
    )
    p_res.add_argument("--jobs", type=int, default=4, help="parallel uv pip compile workers")
    p_res.add_argument("--out-dir", type=Path, default=LOCKS_DIR)
    p_res.add_argument("--uv", default="uv", help="path to uv executable")

    p_diff = sub.add_parser("diff", help="compare locks and list affected CI legs")
    p_diff.add_argument("--base-dir", type=Path, default=LOCKS_DIR)
    p_diff.add_argument("--candidate-dir", type=Path, default=None)
    p_diff.add_argument("--git-base", default=None, help="compare git REF locks vs working tree")
    p_diff.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_diff.add_argument("--exit-code", action="store_true", help="exit 2 when changes exist")

    p_list = sub.add_parser("list-legs", help="list all locks, legs, and unpinned steps")
    p_list.add_argument("--lock", action="append", default=[])
    p_list.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else repo / args.manifest
    pyproject_path = repo / "pyproject.toml"
    pkg_matrix_path = repo / "tools" / "packaging" / "matrix.toml"
    manifest = load_manifest(manifest_path, pyproject_path, pkg_matrix_path, repo)
    pyproject = _load_toml(pyproject_path)

    if args.check and args.command is None:
        args.command = "check"
        args.locks_dir = repo / "tools" / "ci_locks" / "locks"

    if args.command == "check":
        return _cmd_check(args, manifest, pyproject)
    if args.command == "resolve":
        return _cmd_resolve(args, manifest, pyproject)
    if args.command == "diff":
        return _cmd_diff(args, manifest)
    if args.command == "list-legs":
        return _cmd_list_legs(args, manifest)

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
