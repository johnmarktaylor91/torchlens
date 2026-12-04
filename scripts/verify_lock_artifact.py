"""Copy a full set of resolved constraint files from a CI artifact into a candidate tree."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

# A lock refresh can change exact Python package versions. A new URL, index,
# environment, generator directive or constraint format requires code review.
PIN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*==[a-zA-Z0-9][a-zA-Z0-9.!+_-]*")
MAX_LOCK_BYTES = 1024 * 1024


def validate_file(baseline: bytes, candidate: bytes, filename: str) -> None:
    """Allow package pin deltas while keeping the reviewed environment metadata."""
    original = baseline.decode("utf-8").splitlines()
    proposed = candidate.decode("utf-8").splitlines()
    headers = [line for line in proposed if line.startswith("#")]
    if headers != [line for line in original if line.startswith("#")]:
        raise ValueError(f"{filename}: resolver metadata differs from the base commit")
    pins = [line for line in proposed if line and not line.startswith("#")]
    if not pins or any(PIN.fullmatch(line) is None for line in pins):
        raise ValueError(f"{filename}: expected only exact package pins")
    packages = [line.split("==")[0] for line in pins]
    if packages != sorted(set(packages)):
        raise ValueError(f"{filename}: duplicate or unordered package names")


def apply_archive(archive: Path, target: Path) -> None:
    """Validate the complete artifact before applying any of it to a clean worktree."""
    expected = {
        path.name for path in target.glob("*.txt") if path.is_file() and not path.is_symlink()
    }
    with zipfile.ZipFile(archive) as bundle:
        if not expected or sorted(bundle.namelist()) != sorted(expected):
            raise ValueError("lock artifact filenames differ from the base commit")
        validated = {}
        for name in sorted(expected):
            if bundle.getinfo(name).file_size > MAX_LOCK_BYTES:
                raise ValueError(f"{name}: lock artifact exceeds size limit")
            data = bundle.read(name)
            validate_file((target / name).read_bytes(), data, name)
            validated[name] = data
    for name, data in validated.items():
        (target / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("lock_directory", type=Path)
    args = parser.parse_args()
    apply_archive(args.archive, args.lock_directory)
