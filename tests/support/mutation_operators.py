"""Operator mutants: small planted bugs inside one core capture module.

Every other family of ``tests/support/mutation_driver.py`` disarms a VALIDATION
check (a tripwire) and asks whether the suite notices. None of them plants a bug
in the capture path itself, so nothing measured whether the suite notices a
wrong comparison in the code that records each op's parents. This family does
that, in the style of mutmut: each mutant changes exactly one operator site in
a target module and the family's own suite must fail.

Operators (one mutant per site, lexical order over the module):

* ``compare``: swap one comparison operator (``==``/``!=``, ``<``/``>=``,
  ``>``/``<=``, ``is``/``is not``, ``in``/``not in``);
* ``boolop``: swap ``and`` and ``or``;
* ``not``: drop one ``not``;
* ``const``: flip one ``True``/``False`` literal.

The site's own source span is replaced by the parenthesized mutated
expression, so the rest of the file keeps its comments and line numbers. A
mutant whose rewritten file does not parse, or does not differ from the
original tree, refuses the campaign instead of scoring.

Enrollment is by construction: a new comparison in a target module is a new
mutant with no driver edit. Mutant ids are ``O<file index>-<site index>``.
Survivors need a killing test or an equivalence reason in
``EQUIVALENT_OPERATOR_MUTANTS``, keyed by the full site description; the
description carries the line, so an edit that moves the site re-surfaces it as
a survivor and its reason is checked again.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

#: Core capture modules whose operator sites are mutated. The first entry is
#: the per-op argument-slot snapshot: the parent labels, parent argument
#: positions and replay templates of every recorded op are derived from it.
OPERATOR_TARGETS: tuple[str, ...] = ("torchlens/backends/torch/_ops_arg_slots.py",)

#: The operator family's arming suite: the direct unit tests of the targets
#: plus the capture, replay and metadata suites that read what they derive.
OPERATOR_SUITE: list[str] = [
    "tests/test_ops_arg_slots.py",
    "tests/test_arg_positions.py",
    "tests/test_replay_templates_default_capture.py",
    "tests/test_validation.py",
    "tests/test_validation_perturbation_units.py",
    "tests/test_validation_hardening.py",
    "tests/test_oracle_independence.py",
    "tests/test_ancestry_closure_invariant.py",
    "tests/test_replay_corruption_battery.py",
    "tests/test_metadata.py",
    "tests/test_capture_outcome_characterization.py",
    "tests/surface_oracle/test_surface_oracle.py",
]

#: Site description -> reason the mutant cannot change observable behaviour.
#: A survivor listed here is reported EQUIVALENT, not SURVIVOR. Keep each
#: reason specific: name the code path that makes the change unobservable.
EQUIVALENT_OPERATOR_MUTANTS: dict[str, str] = {
    "templates_requested: const False->True @L118": (
        "Trace.__init__ always sets is_replayable, so the getattr default is never read "
        "for a capturing trace"
    ),
    "_tensor_items: const True->False @L132": (
        "the visited flag of a top-level tensor only feeds snapshot_arg_slots' clear set, "
        "and every top-level tensor is already in clear_ids: the extractor's coverage "
        "guard puts each shallow non-Parameter tensor in arg_tensors, "
        "promote_mutated_parameters moves each labeled Parameter there, and an unlabeled "
        "Parameter is excluded from the visited rung by its gate_label clause"
    ),
}

_COMPARE_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.GtE: ast.Lt,
    ast.Gt: ast.LtE,
    ast.LtE: ast.Gt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}


def _enclosing_function(tree: ast.AST) -> dict[int, str]:
    """Map each node id to the name of its innermost enclosing function."""

    owner: dict[int, str] = {}

    def visit(node: ast.AST, name: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else name
            )
            owner[id(child)] = inner
            visit(child, inner)

    visit(tree, "<module>")
    return owner


def _decorator_nodes(tree: ast.AST) -> set[int]:
    """Return the ids of every node inside a decorator expression.

    Decorator flags (``dataclass(frozen=True, slots=True)``) change class
    mechanics, not the module's logic; flipping them is the near-equivalent
    noise mutmut users learn to skip, so they are not sites.
    """

    inside: set[int] = set()
    for node in ast.walk(tree):
        for decorator in getattr(node, "decorator_list", []):
            inside.update(id(child) for child in ast.walk(decorator))
    return inside


def _node_sites(node: ast.AST) -> list[tuple[str, int]]:
    """Return the ``(kind, op index)`` operator sites one node carries."""

    if isinstance(node, ast.Compare):
        return [("compare", i) for i, op in enumerate(node.ops) if type(op) in _COMPARE_SWAPS]
    if isinstance(node, ast.BoolOp):
        return [("boolop", 0)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return [("not", 0)]
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return [("const", 0)]
    return []


def operator_sites(src: str) -> list[tuple[ast.AST, str, int, str]]:
    """Enumerate the mutable operator sites of a module in lexical order.

    Parameters
    ----------
    src:
        Module source.

    Returns
    -------
    list[tuple[ast.AST, str, int, str]]
        One ``(node, kind, op index, description)`` row per site, sorted by
        source position. The description names the enclosing function, the
        operator change and the line, e.g. ``"parents_from_slots: compare
        Eq->NotEq @L231"``; a second like site on the same line ends in ``#2``.
    """

    tree = ast.parse(src)
    owner = _enclosing_function(tree)
    decorated = _decorator_nodes(tree)
    rows: list[tuple[int, int, str, int, ast.AST]] = []
    for node in ast.walk(tree):
        if id(node) in decorated:
            continue
        for kind, index in _node_sites(node):
            rows.append((node.lineno, node.col_offset, kind, index, node))
    rows.sort(key=lambda row: row[:4])
    sites = []
    seen: dict[str, int] = {}
    for lineno, _, kind, index, node in rows:
        text = f"{owner.get(id(node), '<module>')}: {_describe(node, kind, index)} @L{lineno}"
        seen[text] = seen.get(text, 0) + 1
        # Two like operators on one line get ordinal suffixes, so each key is unique.
        sites.append((node, kind, index, text if seen[text] == 1 else f"{text} #{seen[text]}"))
    return sites


def _describe(node: ast.AST, kind: str, index: int) -> str:
    """Name the operator change one site's mutant applies."""

    if kind == "compare":
        assert isinstance(node, ast.Compare)
        before = type(node.ops[index])
        return f"compare {before.__name__}->{_COMPARE_SWAPS[before].__name__}"
    if kind == "boolop":
        assert isinstance(node, ast.BoolOp)
        return "boolop And->Or" if isinstance(node.op, ast.And) else "boolop Or->And"
    if kind == "not":
        return "drop not"
    assert isinstance(node, ast.Constant)
    return f"const {node.value}->{not node.value}"


def _mutated(node: ast.AST, kind: str, index: int) -> ast.AST:
    """Return a mutated deep copy of one site's node."""

    clone = copy.deepcopy(node)
    if kind == "compare":
        assert isinstance(clone, ast.Compare)
        clone.ops[index] = _COMPARE_SWAPS[type(clone.ops[index])]()
    elif kind == "boolop":
        assert isinstance(clone, ast.BoolOp)
        clone.op = ast.Or() if isinstance(clone.op, ast.And) else ast.And()
    elif kind == "not":
        assert isinstance(clone, ast.UnaryOp)
        return clone.operand
    else:
        assert isinstance(clone, ast.Constant)
        clone.value = not clone.value
    return clone


def _offset(lines: list[str], lineno: int, col: int) -> int:
    """Convert a 1-based line and UTF-8 byte column into a string offset."""

    line = lines[lineno - 1]
    return sum(len(text) for text in lines[: lineno - 1]) + len(
        line.encode("utf-8")[:col].decode("utf-8")
    )


def mutate_source(src: str, index: int) -> tuple[str, str]:
    """Apply the ``index``-th operator mutant to a module's source.

    Parameters
    ----------
    src:
        Original module source.
    index:
        Site index into :func:`operator_sites`.

    Returns
    -------
    tuple[str, str]
        The mutated source and the site description.

    Raises
    ------
    SystemExit
        If the index is out of range, or the rewrite does not parse or leaves
        the module's tree unchanged (a mutant that could never score).
    """

    sites = operator_sites(src)
    if not 0 <= index < len(sites):
        raise SystemExit(f"operator site {index} out of range (module has {len(sites)})")
    node, kind, op_index, description = sites[index]
    lines = src.splitlines(keepends=True)
    start = _offset(lines, node.lineno, node.col_offset)
    end = _offset(lines, node.end_lineno or node.lineno, node.end_col_offset or 0)
    replacement = f"({ast.unparse(_mutated(node, kind, op_index))})"
    mutated = src[:start] + replacement + src[end:]
    try:
        changed = ast.dump(ast.parse(mutated)) != ast.dump(ast.parse(src))
    except SyntaxError as exc:
        raise SystemExit(f"operator mutant {description!r} does not parse: {exc}") from exc
    if not changed:
        raise SystemExit(f"operator mutant {description!r} left the module unchanged")
    return mutated, description


def plant_operator(path: Path, index: int) -> tuple[str, str]:
    """Write the ``index``-th operator mutant into ``path``.

    Returns
    -------
    tuple[str, str]
        The file's original source, for restoration, and the site description.
    """

    src = path.read_text(encoding="utf-8")
    mutated, description = mutate_source(src, index)
    path.write_text(mutated, encoding="utf-8")
    return src, description


def derive_operator_mutants(root: Path) -> dict[str, tuple[str, int]]:
    """Enumerate one mutant per operator site of every target module.

    Parameters
    ----------
    root:
        Repository (or sandbox) root holding the targets.

    Returns
    -------
    dict[str, tuple[str, int]]
        Mutant id -> (relative file, site index).
    """

    mutants: dict[str, tuple[str, int]] = {}
    for file_index, rel in enumerate(OPERATOR_TARGETS, start=1):
        path = root / rel
        if not path.exists():
            raise SystemExit(f"operator target {rel} is gone; re-point OPERATOR_TARGETS")
        count = len(operator_sites(path.read_text(encoding="utf-8")))
        if count == 0:
            raise SystemExit(f"operator target {rel} has no operator sites; pick another module")
        for site in range(count):
            mutants[f"O{file_index}-{site:03d}"] = (rel, site)
    return mutants
