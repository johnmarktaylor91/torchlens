"""Module-build-data readers for the root module's calls.

A plain module root's forward runs undecorated, so its one call ``self:1`` is
synthesized to span the whole capture. A bound-method root's owner is
instrumented at the root address, so its calls ``self:1`` .. ``self:N`` are
tallied like a submodule's; these helpers read that tally.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .._data_classes.trace import Trace


def _recorded_root_calls(mbd: dict[str, Any]) -> int:
    """Number of recorded calls of the root module itself, ``0`` when none.

    A plain root's forward runs undecorated (the capture calls it once, so the
    root call is synthesized). A bound-method root's owner is instrumented at
    the root address, so its calls are tallied like a submodule's.
    """
    if "self" not in mbd.get("addresses", []):
        return 0
    return int(mbd["module_num_calls"].get("self", 0))


def _root_address_children(root_meta: dict[str, Any], mbd: dict[str, Any]) -> list[str]:
    """The root's direct children by address (no dots), from its metadata when recorded."""

    root_meta_children = root_meta.get("address_children")
    if root_meta_children is None:
        return [m for m in mbd["top_level_modules"] if m != "self" and "." not in m]
    return [child for child in root_meta_children if child != "self" and "." not in child]


def _child_to_parent_pass_map(mbd: dict[str, Any]) -> dict[str, str]:
    """Map each child call label to its parent call label, defaulting top-level calls to ``self:1``.

    Parameters
    ----------
    mbd:
        Transient ``module_build_data`` mapping populated in postprocess step 9.

    Returns
    -------
    dict[str, str]
        Reverse call-parent map where explicit ``module_pass_children`` links take
        precedence over the ``"self:1"`` default for ``top_level_module_ops``.
    """

    child_to_parent: dict[str, str] = dict.fromkeys(mbd.get("top_level_module_ops", ()), "self:1")
    for parent, children in mbd.get("module_pass_children", {}).items():
        if parent is None:
            continue
        for child in children:
            child_to_parent[child] = parent
    return child_to_parent


def _resolve_call_parent_pass(
    call_label: str,
    mbd: dict[str, Any],
    child_to_parent_pass: dict[str, str] | None,
    top_level_ops: set[str] | frozenset[str] | None,
) -> tuple[str | None, set[str] | frozenset[str] | None]:
    """Resolve one module call's parent call label in O(1) amortized time.

    Checks ``child_to_parent_pass`` first; on a miss, lazily indexes
    ``mbd["top_level_module_ops"]`` once into a set and maps top-level calls to
    ``"self:1"``. When the caller already folded ``top_level_module_ops`` into
    ``child_to_parent_pass`` via ``_child_to_parent_pass_map`` and passed
    ``top_level_ops=frozenset()``, misses stay O(1) without touching
    ``mbd["top_level_module_ops"]``.

    Parameters
    ----------
    call_label:
        Pass-qualified module call label (``"address:pass"``).
    mbd:
        Transient ``module_build_data`` mapping.
    child_to_parent_pass:
        Optional precomputed ``child_call_label -> parent_call_label`` mapping.
    top_level_ops:
        Cached membership container for ``mbd["top_level_module_ops"]``, or
        ``None`` to index lazily on the first miss.

    Returns
    -------
    tuple[str | None, set[str] | frozenset[str] | None]
        Resolved parent call label (or ``None``) and the updated membership cache.
    """

    call_parent_pass = child_to_parent_pass.get(call_label) if child_to_parent_pass else None
    if call_parent_pass is not None:
        return call_parent_pass, top_level_ops
    if top_level_ops is None:
        raw_top_level = mbd["top_level_module_ops"]
        top_level_ops = (
            raw_top_level if isinstance(raw_top_level, (set, frozenset)) else set(raw_top_level)
        )
    if call_label in top_level_ops:
        return "self:1", top_level_ops
    return None, top_level_ops


def _populate_top_level_modules(mbd: dict[str, Any]) -> None:
    """Append unique top-level module addresses from ``top_level_module_ops`` in place.

    Preserves the existing ``mbd["top_level_modules"]`` list identity, any
    pre-populated entries, first-seen insertion order, and bound-method ``self``
    child expansion.

    Parameters
    ----------
    mbd:
        Transient ``module_build_data`` mapping populated in postprocess step 9.
    """

    top_level_modules = mbd["top_level_modules"]
    seen = set(top_level_modules)
    pass_children = mbd["module_pass_children"]
    for module in mbd["top_level_module_ops"]:
        module_no_pass = module.rsplit(":", 1)[0]
        if module_no_pass == "self":
            # A bound-method root's owner call: the modules it called directly
            # are the top-level modules, as under a plain trace of the owner.
            for child in pass_children.get(module, ()):
                child_no_pass = child.rsplit(":", 1)[0]
                if child_no_pass not in seen:
                    seen.add(child_no_pass)
                    top_level_modules.append(child_no_pass)
            continue
        if module_no_pass not in seen:
            seen.add(module_no_pass)
            top_level_modules.append(module_no_pass)


def _populate_module_children(mbd: dict[str, Any]) -> None:
    """Append unique address-level children per parent from ``module_pass_children`` in place.

    Preserves existing per-parent list identities, pre-populated entries,
    lazy key creation on defaultdict targets (parents with only self-children
    are not touched), and first-seen insertion order across multiple passes of
    the same parent module.

    Parameters
    ----------
    mbd:
        Transient ``module_build_data`` mapping populated in postprocess step 9.
    """

    module_children_map = mbd["module_children"]
    state_by_parent: dict[str, tuple[list[str], set[str]]] = {}
    for module_parent, module_children in mbd["module_pass_children"].items():
        parent_addr = module_parent.rsplit(":", 1)[0]
        state = state_by_parent.get(parent_addr)
        for module_child in module_children:
            child_addr = module_child.rsplit(":", 1)[0]
            if child_addr == parent_addr:
                continue
            if state is None:
                target = module_children_map[parent_addr]
                state = (target, set(target))
                state_by_parent[parent_addr] = state
            target, seen = state
            if child_addr not in seen:
                seen.add(child_addr)
                target.append(child_addr)


def _root_call_build_inputs(
    self: Trace, mbd: dict[str, Any]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Child-to-parent call map and input layers per call, as ``_build_module_logs`` derives them."""

    child_to_parent = _child_to_parent_pass_map(mbd)
    input_layers_by_call: dict[str, list[str]] = defaultdict(list)
    for op in self._layer_list:
        for call_label in op._module_context_input_to_module_calls:
            input_layers_by_call[call_label].append(op.layer_label)
    return child_to_parent, input_layers_by_call


def _root_call_children(mbd: dict[str, Any]) -> list[str]:
    """Resolve the root ``self:1`` ModuleCall's direct call children.

    Two capture shapes feed this:

    * Function-root traces (``self`` is synthetic and never appears in an op's
      module stack): the direct children are the outermost real module calls,
      recorded in ``top_level_module_ops`` while ``module_pass_children['self:1']``
      stays empty.
    * Object-module / explicit-self traces (``self`` is itself a traced module,
      so ops carry ``['self:1', child:1, ...]`` stacks): the outermost call IS
      ``self:1`` itself, so ``top_level_module_ops`` collapses to ``['self:1']``
      and the real direct children land in ``module_pass_children['self:1']``.

    Unioning both sources (preserving order, dropping the self-reference) yields
    the correct children in both shapes. Previously only ``top_level_module_ops``
    was consulted, so the explicit-self shape silently dropped every child of
    ``self:1`` -- an asymmetric call-tree the module-hierarchy invariant rightly
    flags (parent lists no children while children point back to ``self:1``).
    """

    children: list[str] = []
    seen: set[str] = set()
    for label in mbd.get("top_level_module_ops", ()):
        if label.rsplit(":", 1)[0] != "self" and label not in seen:
            seen.add(label)
            children.append(label)
    for label in mbd.get("module_pass_children", {}).get("self:1", ()):
        if label != "self:1" and label not in seen:
            seen.add(label)
            children.append(label)
    return children
