"""Governance for the operator mutation family (planted bugs in a capture module).

The family's verdicts are only as good as its operator: a mutant that does not
parse, changes nothing, or changes more than one site would score a hollow
KILLED or a false SURVIVOR. These tests pin the operator on small sources and
on the real target modules.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    """Import a ``tests/support`` script by path (it is not a package import)."""

    path = _REPO_ROOT / "tests" / "support" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_gov_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OPS = _load("mutation_operators")

_SNIPPET = '''
@dataclass(frozen=True)
class C:
    x: int


def f(a, b, c):
    """Doc."""
    if a == b and not c:
        return True
    return a in b or a is None
'''


def test_each_operator_changes_exactly_one_site() -> None:
    """Every planted mutant parses and differs from the original at one node."""

    sites = OPS.operator_sites(_SNIPPET)
    described = [row[3] for row in sites]
    assert described == [
        "f: boolop And->Or @L9",
        "f: compare Eq->NotEq @L9",
        "f: drop not @L9",
        "f: const True->False @L10",
        "f: boolop Or->And @L11",
        "f: compare In->NotIn @L11",
        "f: compare Is->IsNot @L11",
    ], "decorator flags are not sites; every other operator is one site"
    original = ast.dump(ast.parse(_SNIPPET))
    for index in range(len(sites)):
        mutated, _ = OPS.mutate_source(_SNIPPET, index)
        assert ast.dump(ast.parse(mutated)) != original
        assert mutated.count("\n") == _SNIPPET.count("\n"), "line numbers must not move"


def test_mutated_snippet_behaves_differently() -> None:
    """The comparison swap really inverts the branch it guards."""

    mutated, description = OPS.mutate_source(_SNIPPET, 1)
    assert description == "f: compare Eq->NotEq @L9"
    namespace: dict[str, object] = {"dataclass": lambda **_: lambda cls: cls}
    exec(compile(mutated, "<mutant>", "exec"), namespace)
    assert namespace["f"](1, 2, False) is True  # 1 != 2 under the mutant


def test_out_of_range_site_refuses() -> None:
    """A stale site index refuses instead of scoring nothing."""

    with pytest.raises(SystemExit, match="out of range"):
        OPS.mutate_source(_SNIPPET, 99)


@pytest.mark.parametrize("rel", OPS.OPERATOR_TARGETS)
def test_real_targets_derive_a_parseable_family(rel: str) -> None:
    """Every real target has sites, and every site's mutant parses."""

    src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
    sites = OPS.operator_sites(src)
    assert sites, f"{rel} has no operator sites"
    for index in range(len(sites)):
        OPS.mutate_source(src, index)
    mutants = OPS.derive_operator_mutants(_REPO_ROOT)
    assert sum(1 for target, _ in mutants.values() if target == rel) == len(sites)


def test_operator_suite_files_exist_and_driver_routes_the_family() -> None:
    """The family's arming suite exists and the driver lists the family."""

    missing = [rel for rel in OPS.OPERATOR_SUITE if not (_REPO_ROOT / rel).exists()]
    assert not missing, f"operator suite names missing files: {missing}"
    driver = _load("mutation_driver")
    assert "operators" in driver.FAMILIES
    assert driver._SUITES["operators"] == OPS.OPERATOR_SUITE


def test_equivalence_reasons_name_current_sites() -> None:
    """Every recorded equivalence names a site that still exists, with a reason."""

    current = {
        row[3]
        for rel in OPS.OPERATOR_TARGETS
        for row in OPS.operator_sites((_REPO_ROOT / rel).read_text(encoding="utf-8"))
    }
    for rel in OPS.OPERATOR_TARGETS:
        rows = OPS.operator_sites((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert len({row[3] for row in rows}) == len(rows), f"{rel}: site descriptions collide"
    stale = sorted(set(OPS.EQUIVALENT_OPERATOR_MUTANTS) - current)
    assert not stale, f"equivalence reasons for sites that moved or vanished: {stale}"
    assert all(reason.strip() for reason in OPS.EQUIVALENT_OPERATOR_MUTANTS.values())
