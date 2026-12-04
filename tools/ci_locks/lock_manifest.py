"""CI lock specifications, dependency inputs and their reproducibility digests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback (tomli ships with pytest/build)
    import tomli as tomllib  # type: ignore[no-redef]

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
MANIFEST_PATH = HERE / "manifest.toml"
LOCKS_DIR = HERE / "locks"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PACKAGING_MATRIX_PATH = REPO_ROOT / "tools" / "packaging" / "matrix.toml"
PACKAGING_CONSTRAINTS_DIR = REPO_ROOT / "tools" / "packaging" / "constraints"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

INDEX_MODES = frozenset({"cpu", "uv_torch_cpu", "pypi"})
RESOLUTIONS = frozenset({"highest", "lowest", "lowest-direct"})
LOCK_REF_RE = re.compile(r"tools/ci_locks/locks/([a-z0-9_.\-${} ]+)\.txt")
EXACT_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)$")
SELF_PACKAGE = "torchlens"


class LockManifestError(ValueError):
    """Raised when ``manifest.toml`` is malformed or inconsistent."""


@dataclass(frozen=True)
class LockLeg:
    """One CI workflow leg or independent environment consuming a lock."""

    workflow: str
    job: str
    matrix: dict[str, str]
    env: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"workflow": self.workflow, "job": self.job}
        if self.matrix:
            payload["matrix"] = dict(sorted(self.matrix.items()))
        if self.env:
            payload["env"] = self.env
        return payload


@dataclass(frozen=True)
class LockSpec:
    """Declarative specification for one generated lock file."""

    lock_id: str
    python: str
    platform: str
    index_mode: str
    include_project: bool
    extras: tuple[str, ...]
    packages: tuple[str, ...]
    constraints: tuple[str, ...]
    resolution: str | None
    exclude_packages: tuple[str, ...]
    no_deps_packages: tuple[str, ...]
    base_lock: str | None
    wired: bool
    legs: tuple[LockLeg, ...]


@dataclass(frozen=True)
class ManifestData:
    """Loaded manifest defaults, locks, and explicitly unpinned steps."""

    cpu_index_url: str
    pypi_index_url: str
    locks: dict[str, LockSpec]
    unpinned: tuple[dict[str, Any], ...]


def canonicalize_name(name: str) -> str:
    """PEP 503 package name normalization."""

    return re.sub(r"[-_.]+", "-", name).lower()


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _parse_legs(raw_legs: Iterable[dict[str, Any]], lock_id: str) -> tuple[LockLeg, ...]:
    legs: list[LockLeg] = []
    for item in raw_legs:
        workflow = str(item.get("workflow", "")).strip()
        job = str(item.get("job", "")).strip()
        if not workflow or not job:
            raise LockManifestError(f"lock {lock_id!r} has leg missing workflow/job: {item!r}")
        raw_matrix = item.get("matrix", {})
        matrix = {str(k): str(v) for k, v in raw_matrix.items()}
        env_name = item.get("env")
        legs.append(
            LockLeg(
                workflow=workflow,
                job=job,
                matrix=matrix,
                env=str(env_name) if env_name is not None else None,
            )
        )
    if not legs:
        raise LockManifestError(f"lock {lock_id!r} declares no consuming legs")
    return tuple(legs)


def _expand_packaging_extended(
    manifest: dict[str, Any],
    default_platform: str,
    packaging_matrix_path: Path,
) -> dict[str, LockSpec]:
    cfg = manifest.get("packaging_extended", {})
    if not cfg.get("enabled", False):
        return {}
    prefix = str(cfg.get("prefix", "packaging-ext-"))
    group = str(cfg.get("group", "extended"))
    expect = str(cfg.get("expect", "install"))
    wired = bool(cfg.get("wired", False))
    pkg_matrix = _load_toml(packaging_matrix_path)
    default_python = str(pkg_matrix["defaults"]["python"])
    derived: dict[str, LockSpec] = {}
    for set_name, raw in sorted(pkg_matrix["sets"].items()):
        if raw.get("group") != group or raw.get("expect", "install") != expect:
            continue
        lock_id = f"{prefix}{set_name}"
        python_ver = str(raw.get("python", default_python))
        extras = tuple(sorted(str(e) for e in raw.get("extras", ())))
        constraint_rel = f"tools/packaging/constraints/{set_name}.txt"
        derived[lock_id] = LockSpec(
            lock_id=lock_id,
            python=python_ver,
            platform=default_platform,
            index_mode="cpu",
            include_project=True,
            extras=extras,
            packages=(),
            constraints=(constraint_rel,),
            resolution=None,
            exclude_packages=(),
            no_deps_packages=(),
            base_lock=None,
            wired=wired,
            legs=(
                LockLeg(
                    workflow="nightly.yml",
                    job="packaging-extended-install",
                    matrix={"set": set_name, "python": python_ver},
                    env="clean-venv",
                ),
            ),
        )
    return derived


def load_manifest(
    manifest_path: Path = MANIFEST_PATH,
    pyproject_path: Path = PYPROJECT_PATH,
    packaging_matrix_path: Path = PACKAGING_MATRIX_PATH,
    repo_root: Path = REPO_ROOT,
) -> ManifestData:
    """Load and validate ``manifest.toml`` against ``pyproject.toml``."""

    raw = _load_toml(manifest_path)
    if raw.get("schema") != 1:
        raise LockManifestError(f"unsupported manifest schema: {raw.get('schema')!r}")
    defaults = raw["defaults"]
    default_platform = str(defaults["platform"])
    cpu_index_url = str(defaults["cpu_index_url"])
    pypi_index_url = str(defaults["pypi_index_url"])
    pyproject = _load_toml(pyproject_path)
    declared_extras = set(pyproject["project"].get("optional-dependencies", {}))

    locks: dict[str, LockSpec] = {}
    for lock_id, entry in sorted(raw.get("locks", {}).items()):
        index_mode = str(entry.get("index_mode", "cpu"))
        if index_mode not in INDEX_MODES:
            raise LockManifestError(f"lock {lock_id!r} has invalid index_mode {index_mode!r}")
        resolution = entry.get("resolution")
        if resolution is not None and resolution not in RESOLUTIONS:
            raise LockManifestError(f"lock {lock_id!r} has invalid resolution {resolution!r}")
        extras = tuple(str(e) for e in entry.get("extras", ()))
        unknown_extras = sorted(set(extras) - declared_extras)
        if unknown_extras:
            raise LockManifestError(f"lock {lock_id!r} references unknown extras {unknown_extras}")
        constraints = tuple(str(c) for c in entry.get("constraints", ()))
        for rel in constraints:
            if not (repo_root / rel).is_file():
                raise LockManifestError(f"lock {lock_id!r} constraint file missing: {rel}")
        locks[lock_id] = LockSpec(
            lock_id=lock_id,
            python=str(entry["python"]),
            platform=str(entry.get("platform", default_platform)),
            index_mode=index_mode,
            include_project=bool(entry.get("include_project", True)),
            extras=extras,
            packages=tuple(str(p) for p in entry.get("packages", ())),
            constraints=constraints,
            resolution=str(resolution) if resolution is not None else None,
            exclude_packages=tuple(
                canonicalize_name(str(p)) for p in entry.get("exclude_packages", ())
            ),
            no_deps_packages=tuple(str(p) for p in entry.get("no_deps_packages", ())),
            base_lock=str(entry["base_lock"]) if entry.get("base_lock") is not None else None,
            wired=bool(entry.get("wired", True)),
            legs=_parse_legs(entry.get("legs", ()), lock_id),
        )

    derived = _expand_packaging_extended(raw, default_platform, packaging_matrix_path)
    overlap = sorted(set(locks) & set(derived))
    if overlap:
        raise LockManifestError(f"derived packaging locks collide with manifest locks: {overlap}")
    locks.update(derived)
    _validate_base_locks(locks)
    unpinned = tuple(raw.get("unpinned", ()))
    return ManifestData(
        cpu_index_url=cpu_index_url,
        pypi_index_url=pypi_index_url,
        locks=locks,
        unpinned=unpinned,
    )


def _validate_base_locks(locks: dict[str, LockSpec]) -> None:
    for lock_id, spec in locks.items():
        seen = {lock_id}
        curr = spec.base_lock
        while curr is not None:
            if curr not in locks:
                raise LockManifestError(f"lock {lock_id!r} names unknown base_lock {curr!r}")
            if curr in seen:
                raise LockManifestError(f"cyclic base_lock chain involving {lock_id!r}")
            seen.add(curr)
            curr = locks[curr].base_lock


def _expanded_pyproject_deps(pyproject: dict[str, Any], extras: tuple[str, ...]) -> dict[str, Any]:
    """Extract the dependency declarations relevant to one lock for input hashing."""

    opt = pyproject["project"].get("optional-dependencies", {})
    collected: dict[str, list[str]] = {}
    queue = list(extras)
    while queue:
        name = queue.pop(0)
        if name in collected:
            continue
        reqs = list(opt.get(name, ()))
        collected[name] = reqs
        for req in reqs:
            match = re.match(r"^torchlens\[([^\]]+)\]", req.strip())
            if match:
                for sub in match.group(1).split(","):
                    sub_name = sub.strip()
                    if sub_name and sub_name not in collected:
                        queue.append(sub_name)
    return {
        "dependencies": list(pyproject["project"].get("dependencies", ())),
        "optional-dependencies": dict(sorted(collected.items())),
    }


def compute_inputs_digest(
    spec: LockSpec,
    manifest: ManifestData,
    pyproject: dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> str:
    """Compute a deterministic SHA-256 hex digest of all inputs for ``spec``."""

    constraint_contents = {
        rel: (repo_root / rel).read_text(encoding="utf-8") for rel in spec.constraints
    }
    payload: dict[str, Any] = {
        "lock_id": spec.lock_id,
        "python": spec.python,
        "platform": spec.platform,
        "index_mode": spec.index_mode,
        "include_project": spec.include_project,
        "extras": list(spec.extras),
        "packages": list(spec.packages),
        "constraints": constraint_contents,
        "resolution": spec.resolution,
        "exclude_packages": list(spec.exclude_packages),
        "no_deps_packages": list(spec.no_deps_packages),
        "base_lock": spec.base_lock,
    }
    if spec.index_mode == "cpu":
        payload["cpu_index_url"] = manifest.cpu_index_url
        payload["pypi_index_url"] = manifest.pypi_index_url
    elif spec.index_mode == "pypi":
        payload["pypi_index_url"] = manifest.pypi_index_url
    if spec.include_project:
        payload["pyproject"] = _expanded_pyproject_deps(pyproject, spec.extras)
    if spec.base_lock is not None:
        payload["base_lock_digest"] = compute_inputs_digest(
            manifest.locks[spec.base_lock], manifest, pyproject, repo_root
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
