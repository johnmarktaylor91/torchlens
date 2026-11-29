"""Argument-position edge labels and the same-pair parallel argument-edge merge.

Split out of ``_render_edges.py`` under the R43 file-size ratchet. When the
visual dedupe merges distinct dataflow edges into one arrow (several ops inside
a collapsed box fed by one tensor), the arrow carries no count: a count on an
arrow read as a run count, which only ``(xN)`` on nodes and boxes states.
"""

from collections import Counter
from typing import Any

import graphviz

from .._utils._record_group_table import record_member
from ._render_utils import html_escape
from ._typography import edge_annotation_pt

__all__ = [
    "_ARG_LABEL_MIDPOINT_FANIN",
    "_html_argument_edge_label",
    "_merge_parallel_arg_midpoint",
    "_parent_occurrence_labels",
    "_register_arg_midpoint_edge",
    "_set_argument_edge_label",
]


def _parent_occurrence_labels(node: Any) -> list[str]:
    """Return ``node.parents`` with each parent repeated once per argument position it fills.

    ``parents`` lists a repeated operand once, yet ``cat([x, x])`` draws two edges, so the
    rendered fan-in counts one entry per attributed position (one for an unattributed parent).
    """

    positions = record_member(node, "parent_arg_positions", None) or {}
    counts = Counter(
        label for domain in ("args", "kwargs") for label in (positions.get(domain) or {}).values()
    )
    return [parent for parent in node.parents for _ in range(counts.get(parent) or 1)]


# The argument-label channel routes through the same tuned one-cell-table
# builder as every other head/tail label (vizmech): head/tail labels
# reserve NO layout space in graphviz, so an unpadded bold 10-pt label sits
# inside the node it annotates and gets speared by arrowheads on essentially
# every multi-input op. Padding 6 / 8 pt / non-bold measured the corpus label
# audit 433 -> 139 violations with zero regressions and +0.0% width.
_ARG_EDGE_LABEL_PAD = 6
_ARG_EDGE_LABEL_TABLE = (
    f'<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="{_ARG_EDGE_LABEL_PAD}">'
)
_ARG_EDGE_LABEL_SUFFIX = "</FONT></TD></TR></TABLE>>"


def _arg_edge_label_prefix() -> str:
    """Return the argument-label opening, sized by the active edge typography."""

    return f'{_ARG_EDGE_LABEL_TABLE}<TR><TD><FONT POINT-SIZE="{edge_annotation_pt()}">'


#: Visible fan-in at/above which a child op's argument labels relocate from
#: ``headlabel`` to a midpoint ``label``. Graphviz
#: reserves layout space ONLY for midpoint labels; every head label of a
#: node is painted post-layout at one default radius, so they smear into
#: one band as fan-in grows. Sweep provenance (toy N-way cat ladder, dot
#: 2.43, hard geometry violations): fan-in 3/4/5/6/8/12/24 measured
#: 0/1/0/3/11/15/75 with headlabels and 0 at EVERY degree after midpoint
#: relocation (+5-10% canvas area; densenet121 collapse=auto: 302
#: arg-label violations -> 0). Per-edge ``labeldistance``/``labelangle``
#: staggering was swept FIRST and is dominated by the unset baseline at
#: every grid point (place_portlabel trap, playbook s1): 15 -> 20..38 and
#: 75 -> 86..214. PORTABILITY: the threshold conditions on an emit-time
#: structural fact (visible parent count), never on font metrics.
_ARG_LABEL_MIDPOINT_FANIN = 4

#: Registry-key marker for the same-pair parallel arg-edge merge; namespaced
#: so entries can share the render entrypoint's ``deduped_edge_registry``
#: without colliding with visual-dedupe keys (those are
#: ``(tail, head, signature)`` tuples of edge attrs, never this literal).
_ARG_MERGE_KEY_MARKER = "__tl_arg_midpoint_merge__"


def _arg_midpoint_registry_key(tail_name: str, head_name: str) -> tuple[str, str, str]:
    """Registry key for one rendered (tail, head) pair's merged arg edge."""

    return (_ARG_MERGE_KEY_MARKER, tail_name, head_name)


def _html_argument_edge_label(rows: list[str]) -> str:
    """Return the padded HTML label for argument-position rows.

    Parameters
    ----------
    rows:
        Plain-text argument rows (``"arg 0"``, ``"kwarg mask"``); escaped here.

    Returns
    -------
    str
        Graphviz HTML label string with an even transparent margin.
    """

    text = "<BR/>".join(html_escape(row) for row in rows)
    return f"{_arg_edge_label_prefix()}{text}{_ARG_EDGE_LABEL_SUFFIX}"


def _argument_edge_label_rows_text(arg_label: str) -> str | None:
    """Return the inner row text of a builder-shaped argument label, else ``None``."""

    prefix = _arg_edge_label_prefix()
    if arg_label.startswith(prefix) and arg_label.endswith(_ARG_EDGE_LABEL_SUFFIX):
        return arg_label[len(prefix) : -len(_ARG_EDGE_LABEL_SUFFIX)]
    return None


def _set_argument_edge_label(
    edge_dict: dict[str, Any],
    arg_label: str,
    *,
    prefer_midpoint: bool = False,
    rolled: bool = False,
) -> str:
    """Attach an argument-position label without overwriting semantic edge labels.

    Args:
        edge_dict:
            Mutable Graphviz edge attribute dict.
        arg_label:
            HTML label string describing edge argument positions.
        prefer_midpoint:
            High-fan-in mode: route the label to a midpoint
            ``label`` -- which graphviz reserves real layout space for --
            when no semantic midpoint label occupies the slot; a taken slot
            falls back to the historical head/xlabel chain.
        rolled:
            Rolled drawing: a label with no pass range beside it takes the free midpoint.

    A head slot already taken (a rolled ``In 2-3`` pass range) sends the argument
    label to a free midpoint before the ``xlabel`` fallback: Graphviz reserves
    layout space for the midpoint, and the pass range stays at the node it names.

    Returns:
        The channel the label landed on: ``"label"``, ``"headlabel"``,
        ``"midpoint"`` (the free midpoint after a taken head slot; not merged with
        same-pair parallel edges, whose head labels differ), or ``"xlabel"``.
    """
    if (prefer_midpoint or (rolled and "headlabel" not in edge_dict)) and "label" not in edge_dict:
        edge_dict["label"] = arg_label
        return "label" if prefer_midpoint else "midpoint"
    if "headlabel" not in edge_dict:
        edge_dict["headlabel"] = arg_label
        return "headlabel"
    if "label" not in edge_dict:
        edge_dict["label"] = arg_label
        return "midpoint"
    if "xlabel" not in edge_dict:
        edge_dict["xlabel"] = arg_label
        return "xlabel"
    if edge_dict["xlabel"] == arg_label:
        return "xlabel"
    # Two builder-shaped labels merge into ONE table (two sibling tables under
    # one HTML root are not a valid graphviz label); anything else keeps the
    # historical tag surgery for foreign label shapes.
    existing_rows = _argument_edge_label_rows_text(edge_dict["xlabel"])
    new_rows = _argument_edge_label_rows_text(arg_label)
    if existing_rows is not None and new_rows is not None:
        edge_dict["xlabel"] = (
            f"{_arg_edge_label_prefix()}{existing_rows}<BR/>{new_rows}{_ARG_EDGE_LABEL_SUFFIX}"
        )
        return "xlabel"
    edge_dict["xlabel"] = edge_dict["xlabel"][:-1] + "<br/>" + arg_label[1:]
    return "xlabel"


def _rewrite_emitted_edge(
    graphviz_graph: graphviz.Digraph, body_index: int, edge_dict: dict[str, Any]
) -> None:
    """Rewrite one already-emitted edge statement in place (label updates).

    Statement order -- and therefore DOT byte determinism for untouched
    renders -- is unchanged.
    """

    calls = getattr(graphviz_graph, "calls", None)
    if calls is not None:
        from .render_ir import RenderIRDotStatement

        calls[body_index] = RenderIRDotStatement("edge", (), tuple(edge_dict.items()))
    else:
        rewrite = graphviz.Digraph()
        rewrite.edge(**edge_dict)
        graphviz_graph.body[body_index] = rewrite.body[-1]


def _register_arg_midpoint_edge(
    registry: dict[tuple[Any, ...], dict[str, Any]] | None,
    tail_name: str,
    head_name: str,
    edge_dict: dict[str, Any],
    body_index: int | None,
) -> None:
    """Record one emitted midpoint-arg-labeled edge for same-pair merging.

    ``registry`` is the render entrypoint's cross-call registry (or ``None``);
    ``body_index`` is the emitted statement's index in ``graphviz_graph.body``,
    or ``None`` for cluster-queued edges (their dicts stay mutable until
    serialization).
    """

    if registry is None:
        return
    registry[_arg_midpoint_registry_key(tail_name, head_name)] = {
        "edge_dict": edge_dict,
        "body_index": body_index,
    }


def _merge_parallel_arg_midpoint(
    registry: dict[tuple[Any, ...], dict[str, Any]] | None,
    tail_name: str,
    head_name: str,
    arg_label: str,
    graphviz_graph: graphviz.Digraph,
) -> bool:
    """Fold a same-pair parallel arg edge into the pair's merged edge.

    High-fan-in mode: when a collapsed source feeds one child at N
    argument slots, N visually identical parallel edges each carrying one
    ``arg (0, k)`` head label rendered as an unreadable smear -- and the
    per-edge indices carried no distinguishing information, because every
    edge connected the SAME two rendered boxes. Under midpoint relocation
    the pair renders as ONE edge whose reserved-space midpoint label lists
    every argument row (arrival order, deduplicated), so the slot inventory
    stays exactly recoverable; this follows the run-fold ellipsis
    precedent (one summary edge over N parallel occurrence edges).

    Returns ``True`` when the occurrence was merged (the caller skips
    emitting it), ``False`` when no merged edge exists yet or either label
    is not builder-shaped.
    """

    if registry is None:
        return False
    entry = registry.get(_arg_midpoint_registry_key(tail_name, head_name))
    if entry is None:
        return False
    existing_label = entry["edge_dict"].get("label", "")
    existing_rows = _argument_edge_label_rows_text(existing_label)
    new_rows = _argument_edge_label_rows_text(arg_label)
    if existing_rows is None or new_rows is None:
        return False
    seen_rows = existing_rows.split("<BR/>")
    add_rows = [row for row in new_rows.split("<BR/>") if row not in seen_rows]
    if add_rows:
        merged = "<BR/>".join(seen_rows + add_rows)
        entry["edge_dict"]["label"] = f"{_arg_edge_label_prefix()}{merged}{_ARG_EDGE_LABEL_SUFFIX}"
        if entry["body_index"] is not None:
            _rewrite_emitted_edge(graphviz_graph, entry["body_index"], entry["edge_dict"])
    return True
