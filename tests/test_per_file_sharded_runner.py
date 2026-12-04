"""Argument handling of scripts/run_pytest_per_file_sharded.py (weekly slow tier)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_pytest_per_file_sharded.py"


def _load_runner() -> ModuleType:
    """Import the runner script as a module."""

    spec = importlib.util.spec_from_file_location("run_pytest_per_file_sharded", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before executing: the script's dataclasses resolve their module via sys.modules.
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_file_batch_size_overrides_parse_per_file() -> None:
    runner = _load_runner()
    parsed = runner.parse_file_batch_sizes(["tests/test_a.py=1", "tests/test_b.py=5"])
    assert parsed == {"tests/test_a.py": 1, "tests/test_b.py": 5}


@pytest.mark.parametrize("spec", ["tests/test_a.py", "=3", "tests/test_a.py=0"])
def test_malformed_file_batch_size_refuses(spec: str) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError):
        runner.parse_file_batch_sizes([spec])


def test_file_shards_execute_every_original_batch_once(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    files = [f"tests/test_{letter}.py" for letter in "abcde"]
    monkeypatch.setattr(runner, "discover_test_files", lambda marker, roots: files)
    batches = []
    monkeypatch.setattr(
        runner,
        "plan_run_units",
        lambda marker, path, size: [runner._RunUnit(path, (path,))],
    )

    def run(argv, **kwargs):
        batches.append(argv[3])
        return runner.subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    for index in (1, 2):
        assert (
            runner.run_sharded(
                ["tests"],
                "slow",
                tmp_path,
                tmp_path / "merged.xml",
                [],
                20,
                {files[0]: 1},
                (index, 2),
            )
            == 0
        )
    assert batches == files[::2] + files[1::2]
    assert sorted(batches) == files


def test_allocator_settings_apply_only_to_named_singleton(monkeypatch) -> None:
    runner = _load_runner()
    node = "tests/test_model.py::test_large"
    monkeypatch.setenv("PYTHONHASHSEED", "53")
    env = runner.allocator_environment(node, (node,))
    assert env["PYTHONHASHSEED"] == "53"
    assert env["MALLOC_ARENA_MAX"] == "2"
    assert env["MALLOC_MMAP_THRESHOLD_"] == env["MALLOC_TRIM_THRESHOLD_"] == "131072"
    assert runner.allocator_environment(node, ("tests/test_other.py",)) is None
    assert runner.allocator_environment(node, (node, "tests/test_other.py")) is None
    assert runner.allocator_environment(None, (node,)) is None
