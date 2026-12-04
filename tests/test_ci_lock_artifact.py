"""The upstream dependency resolver may replace only a complete valid lock set."""

import zipfile
from pathlib import Path

import pytest

from scripts.verify_lock_artifact import apply_archive

BASE = b"# environment: py311\nfoo==1.0\n"
UPDATE = b"# environment: py311\nfoo==1.1\n"


@pytest.mark.parametrize(
    "entry,contents",
    [
        ("b.txt", UPDATE),
        ("../b.txt", UPDATE),
        ("b.txt", b"# environment: py312\nfoo==1.1\n"),
        ("b.txt", b"# environment: py311\n--extra-index-url https://example.org\n"),
        ("b.txt", b"# environment: py311\nfoo==1.1\nfoo==1.2\n"),
    ],
)
def test_lock_refresh_validates_whole_archive_before_writing(
    tmp_path: Path, entry: str, contents: bytes
) -> None:
    """An invalid second entry must leave even the valid first lock untouched."""
    target = tmp_path / "locks"
    target.mkdir()
    paths = [target / name for name in ("a.txt", "b.txt")]
    for path in paths:
        path.write_bytes(BASE)
    archive = tmp_path / "ci-locks.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("a.txt", UPDATE)
        bundle.writestr(entry, contents)
    if entry == "b.txt" and contents == UPDATE:
        apply_archive(archive, target)
        assert [path.read_bytes() for path in paths] == [UPDATE, UPDATE]
    else:
        with pytest.raises(ValueError):
            apply_archive(archive, target)
        assert [path.read_bytes() for path in paths] == [BASE, BASE]
        assert not (tmp_path / "b.txt").exists()
