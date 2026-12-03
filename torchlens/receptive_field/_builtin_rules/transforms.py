"""Shape, ordering, slicing, concatenation, and padding RF rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from typing import Any

from .._alias_geometry import _OPAQUE_SLICE
from .._reshape_blocks import Block, block_decomposition
from .._rules import (
    ReceptiveFieldRuleContext,
    _normalize_rule_name,
    _RuleResult,
    register_rf_rule,
)
from ._utils import int_tuple, parent_roles


def _axis_map_result(
    mapping: Mapping[int, int],
    *,
    note: str,
    selected_parent_axes: Sequence[int] = (),
    out_axis_edges: Mapping[int, tuple[int, int]] | None = None,
    selected_parent_indices: Mapping[int, int] | None = None,
    blocks: Sequence[Block] = (),
) -> _RuleResult:
    """Build an axis-map result with optional fixed-index parent axes.

    Parameters
    ----------
    mapping:
        Output-axis to parent-axis correspondence.
    note:
        Provenance note for the resulting rule.
    selected_parent_axes:
        Parent axes removed by scalar indexing. Without a recorded index they
        cannot be represented as output-indexed grids and are conservatively
        bounded by their full extent (honestly non-exact for extent > 1).
    out_axis_edges:
        Per-surviving-output-axis affine ``(step, start)`` slice maps
        (``parent = step * out + start``). Omitted axes are identity. The
        rank-changing path must carry these computed edges: discarding them
        would silently drop every slice offset under an exact claim.
    selected_parent_indices:
        Normalized integer index per scalar-selected parent axis. A recorded
        index lets the query walk narrow the axis to its exact singleton
        instead of the conservative full-extent bound.
    blocks:
        Mixed reshape blocks ``(parent axes, out axes)`` whose coordinates are
        a row-major regrouping. The per-unit walks enumerate them exactly; the
        descriptor engines widen their axes to an inexact whole extent.

    Returns
    -------
    _RuleResult
        Exact surviving-axis mapping with honest selected-axis metadata.
    """

    return _RuleResult(
        "axis_map",
        {
            "out_to_parent_axis": dict(mapping),
            "selected_parent_axes": tuple(selected_parent_axes),
            "out_axis_edges": dict(out_axis_edges or {}),
            "selected_parent_indices": dict(selected_parent_indices or {}),
            "blocks": tuple(blocks),
        },
        note,
    )


def _shape_axis_map(
    parent_shape: Sequence[int], output_shape: Sequence[int]
) -> dict[int, int] | None:
    """Match axes across reshapes that only insert or remove singleton dimensions.

    Parameters
    ----------
    parent_shape:
        Shape before the structural transform.
    output_shape:
        Shape after the structural transform.

    Returns
    -------
    dict[int, int] | None
        Output-to-parent map, or ``None`` when non-singleton axes were mixed.
    """

    parent_non_singleton = [axis for axis, extent in enumerate(parent_shape) if extent != 1]
    output_non_singleton = [axis for axis, extent in enumerate(output_shape) if extent != 1]
    if [parent_shape[axis] for axis in parent_non_singleton] != [
        output_shape[axis] for axis in output_non_singleton
    ]:
        return None
    mapping = dict(zip(output_non_singleton, parent_non_singleton, strict=True))
    unused_parent = [axis for axis, extent in enumerate(parent_shape) if extent == 1]
    for output_axis, extent in enumerate(output_shape):
        if extent == 1 and unused_parent:
            mapping[output_axis] = unused_parent.pop(0)
    return mapping


#: Argument roles of a reshape's data operand; every other traced parent is a
#: size argument (``x.view(bsz, seq_len, -1)`` with 0-d tensor sizes).
_RESHAPE_DATA_ROLES = frozenset({"args:0", "kwargs:input", "kwargs:self"})


@register_rf_rule("flatten", "reshape", "view", "squeeze", "unsqueeze")
def reshape(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Remap singleton-only reshapes exactly and refuse mixed-axis identities.

    The axis map describes the data operand only. A traced size argument (a 0-d
    tensor read from ``shape_as_tensor``) sets the layout of every output unit,
    so it gets a whole-extent upper bound; applying the data operand's axis map
    to it named axes a 0-d parent does not have.
    """

    parents = tuple(context.op.parents or ())
    if len(parents) <= 1:
        if not context.in_shapes:
            return context.unknown("reshape is missing its input shape")
        return _reshape_data_result(context, context.in_shapes[0])
    data = [
        (label, shape)
        for label, shape in zip(parents, context._parent_shapes, strict=False)
        if parent_roles(context, label) & _RESHAPE_DATA_ROLES
    ]
    if len(data) != 1 or data[0][1] is None:
        return context.unknown("reshape data operand is not one traced parent with a shape")
    data_label, data_shape = data[0]
    return _RuleResult(
        "per_parent",
        {
            "by_parent": {data_label: _reshape_data_result(context, tuple(data_shape))},
            "default": context.full(
                "all", exact=False, note="a traced reshape size sets every output unit's layout"
            ),
        },
        None,
    )


def _reshape_data_result(
    context: ReceptiveFieldRuleContext, parent_shape: Sequence[int]
) -> _RuleResult:
    """Map the reshape's data operand (``parent_shape``) onto its output axes."""

    mapping = _shape_axis_map(parent_shape, context.out_shape)
    if mapping is None:
        return _block_reshape(context, parent_shape)
    mapped_parent_axes = set(mapping.values())
    removed_singletons = tuple(
        axis
        for axis, extent in enumerate(parent_shape)
        if axis not in mapped_parent_axes and extent == 1
    )
    return _axis_map_result(
        mapping,
        selected_parent_axes=removed_singletons,
        note="reshape only inserts or removes singleton axes",
    )


def _block_reshape(context: ReceptiveFieldRuleContext, parent_shape: Sequence[int]) -> _RuleResult:
    """Map a reshape that regroups contiguous axes (``(B, S, H*D) <-> (B, S, H, D)``)."""

    blocks = block_decomposition(parent_shape, context.out_shape)
    if blocks is None:
        return context.dissolve(note="reshape has no contiguous axis regrouping")
    out_shape = context.out_shape
    mapping: dict[int, int] = {}
    removed: list[int] = []
    mixed: list[Block] = []
    for parent_axes, out_axes in blocks:
        parent_real = [axis for axis in parent_axes if parent_shape[axis] != 1]
        out_real = [axis for axis in out_axes if out_shape[axis] != 1]
        parent_single = [axis for axis in parent_axes if parent_shape[axis] == 1]
        out_single = [axis for axis in out_axes if out_shape[axis] == 1]
        if len(parent_real) <= 1 and len(out_real) <= 1:
            if parent_real and out_real:
                mapping[out_real[0]] = parent_real[0]
            mapping.update(zip(out_single, parent_single, strict=False))
            removed.extend(parent_single[len(out_single) :])
        else:
            mixed.append((tuple(parent_real), tuple(out_real)))
            removed.extend(parent_single)
    return _axis_map_result(
        mapping,
        selected_parent_axes=tuple(removed),
        blocks=tuple(mixed),
        note="reshape regroups contiguous axes: per-unit queries enumerate the regrouped "
        "coordinates exactly, the descriptor widens them to an upper bound",
    )


def _split_start(
    name: str, context: ReceptiveFieldRuleContext, index: int, extent: int
) -> int | None:
    """Return the parent offset of chunk ``index`` for one split-family op."""

    if name in {"split", "unsafesplit", "splitwithsizes"}:
        sections = context.arg("split_size_or_sections", context.arg("split_sizes", context.arg(0)))
        if isinstance(sections, int) and sections > 0:
            return index * sections
        sizes = int_tuple(sections)
        return None if sizes is None or index >= len(sizes) else sum(sizes[:index])
    if name in {"chunk", "unsafechunk"}:
        chunks = context.arg("chunks", context.arg(0))
        if not isinstance(chunks, int) or chunks <= 0:
            return None
        return index * ceil(extent / chunks)
    if name == "tensorsplit":
        sections = context.arg("indices_or_sections", context.arg("sections", context.arg(0)))
        if isinstance(sections, int) and sections > 0:
            base, remainder = divmod(extent, sections)
            return index * base + min(index, remainder)
        indices = int_tuple(sections)
        if indices is None or index > len(indices):
            return None
        return 0 if index == 0 else indices[index - 1]
    return None


@register_rf_rule(
    "split",
    "unsafe_split",
    "split_with_sizes",
    "chunk",
    "unsafe_chunk",
    "tensor_split",
    "unbind",
)
def split(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Offset one chunk of a split along its dimension; ``unbind`` selects one index."""

    if not context.in_shapes:
        return context.unknown("split is missing its input shape")
    parent_shape = tuple(context.in_shapes[0])
    rank = len(parent_shape)
    index = context.op.multi_output_index
    if not isinstance(index, int) or rank == 0:
        return context.unknown("split output index was not captured")
    name = _normalize_rule_name(str(context.op.func_name))
    dim = context.arg("dim", context.arg(0 if name == "unbind" else 1, 0))
    if not isinstance(dim, int):
        return context.unknown("split dimension was not captured")
    dim %= rank
    if name == "unbind":
        if len(context.out_shape) != rank - 1:
            return context.unknown("unbind output rank does not drop one axis")
        surviving = [axis for axis in range(rank) if axis != dim]
        return _axis_map_result(
            dict(enumerate(surviving)),
            selected_parent_axes=(dim,),
            selected_parent_indices={dim: index},
            note="unbind selects one index along its dimension",
        )
    start = _split_start(name, context, index, parent_shape[dim])
    if (
        start is None
        or len(context.out_shape) != rank
        or start + int(context.out_shape[dim]) > parent_shape[dim]
    ):
        return context.unknown(
            "split chunk offset could not be derived from the captured arguments"
        )
    edges = {dim: (1, start)} if start else {}
    return _axis_map_result(
        {axis: axis for axis in range(rank)},
        out_axis_edges=edges,
        note="split chunk offsets its dimension by the chunk start",
    )


@register_rf_rule("permute", "transpose", "movedim", "swapaxes")
def permute(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Use an exact captured output-to-parent axis mapping when dimensions are known."""

    rank = len(context.in_shapes[0]) if context.in_shapes else len(context.out_shape)
    name = str(context.op.func_name).replace("_", "").lower()
    positional = tuple(context.op.call.non_tensor_pos_args)
    if name == "permute":
        dims = positional
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        normalized = int_tuple(dims)
        if normalized is None or len(normalized) != rank:
            return context.unknown("permutation dimensions were not captured")
        order = tuple(axis % rank for axis in normalized)
    elif name == "transpose":
        dim0 = context.cfg("dim0", context.arg("dim0", None))
        dim1 = context.cfg("dim1", context.arg("dim1", None))
        if not isinstance(dim0, int) or not isinstance(dim1, int):
            return context.unknown("transpose dim0/dim1 were not captured")
        order_list = list(range(rank))
        first, second = dim0 % rank, dim1 % rank
        order_list[first], order_list[second] = order_list[second], order_list[first]
        order = tuple(order_list)
    elif name == "swapaxes":
        if len(positional) < 2 or not all(isinstance(item, int) for item in positional[:2]):
            return context.unknown("swapaxes dimensions were not captured")
        order_list = list(range(rank))
        first, second = int(positional[0]) % rank, int(positional[1]) % rank
        order_list[first], order_list[second] = order_list[second], order_list[first]
        order = tuple(order_list)
    else:
        if len(positional) < 2:
            return context.unknown("movedim source/destination dimensions were not captured")
        sources = int_tuple(positional[0])
        destinations = int_tuple(positional[1])
        if sources is None or destinations is None or len(sources) != len(destinations):
            return context.unknown("movedim dimensions were malformed")
        normalized_sources = tuple(axis % rank for axis in sources)
        normalized_destinations = tuple(axis % rank for axis in destinations)
        remaining = [axis for axis in range(rank) if axis not in normalized_sources]
        for destination, source in sorted(zip(normalized_destinations, normalized_sources)):
            remaining.insert(destination, source)
        order = tuple(remaining)
    if sorted(order) != list(range(rank)):
        return context.unknown("permutation dimensions did not form a complete axis order")
    return context.axis_map(
        dict(enumerate(order)),
        note="structural permutation preserves axis coordinates exactly",
    )


@register_rf_rule("cat", "concat", "stack")
def concatenate(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Route each concatenated parent through the engine's ordinary branch union."""

    if not context.in_shapes:
        return context.unknown("concatenation is missing parent shapes")
    raw_dim = context.cfg("dim", context.arg("dim", 0))
    if not isinstance(raw_dim, int):
        return context.unknown("concatenation dimension was not captured")
    is_stack = str(context.op.func_name).replace("_", "").lower() == "stack"
    rank = len(context.out_shape)
    axis = raw_dim % rank
    return _RuleResult(
        "passthrough",
        {"concatenate_axis": axis, "stack": is_stack},
        "concatenated parents are slice-routed and unioned by the engine",
    )


@register_rf_rule(
    "pad",
    "constant_pad_nd",
    "reflection_pad1d",
    "reflection_pad2d",
    "reflection_pad3d",
    "replication_pad1d",
    "replication_pad2d",
    "replication_pad3d",
)
def pad(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Map padded coordinates to exact constant, reflected, or replicated sources."""

    if not context.in_shapes:
        return context.unknown("padding is missing its input shape")
    parent_shape = context.in_shapes[0]
    raw_padding = context.cfg("padding", context.arg("pad", None))
    padding = int_tuple(raw_padding)
    if padding is None or len(padding) % 2 or len(padding) > 2 * len(parent_shape):
        return context.unknown("padding widths were not captured as integer pairs")
    mode = str(context.cfg("mode", context.arg("mode", "constant"))).lower()
    padded_rank = len(padding) // 2
    left_by_axis = [0] * len(parent_shape)
    for local_axis in range(padded_rank):
        parent_axis = len(parent_shape) - 1 - local_axis
        left_by_axis[parent_axis] = padding[2 * local_axis]

    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    first_padded_axis = len(parent_shape) - padded_rank
    for axis, extent in enumerate(parent_shape[first_padded_axis:], start=first_padded_axis):
        left = left_by_axis[axis]
        if mode == "constant" or axis < len(parent_shape) - padded_rank:
            edges.append(((1, -left), (1, -left)))
        else:
            edges.append(((0, 0), (0, extent - 1)))

    def map_padding_indices(local_axis: int, output_set: Any) -> tuple[Sequence[int], bool]:
        """Map one output index set through the captured padding mode exactly.

        Parameters
        ----------
        local_axis:
            Axis index within the full-rank edge tuple.
        output_set:
            Engine-owned bounded output index set.

        Returns
        -------
        tuple[collections.abc.Sequence[int], bool]
            Mapped source indices and exactness.
        """

        parent_axis = first_padded_axis + local_axis
        extent = parent_shape[parent_axis]
        left = left_by_axis[parent_axis]
        mapped: list[int] = []
        for output_index in output_set.values():
            source = int(output_index) - left
            if mode == "constant":
                if 0 <= source < extent:
                    mapped.append(source)
            elif mode in {"replicate", "replication"}:
                mapped.append(min(max(source, 0), extent - 1))
            elif mode in {"reflect", "reflection"}:
                if extent <= 1:
                    return (), False
                period = 2 * (extent - 1)
                reflected = source % period
                mapped.append(reflected if reflected < extent else period - reflected)
            else:
                return tuple(range(extent)), False
        return mapped, mode in {"constant", "replicate", "replication", "reflect", "reflection"}

    return _RuleResult(
        "window_edges",
        {
            "per_axis_edges": edges,
            "exact": mode == "constant",
            "preserve_non_window_axes": True,
        },
        f"{mode} padding maps output coordinates to captured input borders",
        map_index_set=map_padding_indices,
    )


def _unmapped_index_note(item: object) -> str:
    """Explain why a captured index cannot be mapped to input coordinates."""

    if getattr(item, "type_name", None) == "builtins.slice":
        return _OPAQUE_SLICE
    return "getitem uses tensor or data-dependent indexing"


@register_rf_rule("getitem")
def getitem(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Map basic integer and slice indexing without tainting descendants."""

    if not context.in_shapes or not context.op.call.non_tensor_pos_args:
        return context.unknown("getitem index metadata was not captured")
    parent_shape = context.in_shapes[0]
    raw_key = context.op.call.non_tensor_pos_args[0]
    key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
    expanded: list[object] = []
    ellipsis_count = sum(item is Ellipsis for item in key)
    if ellipsis_count > 1:
        return context.unknown("getitem contains multiple ellipses")
    consumed = sum(item is not None and item is not Ellipsis for item in key)
    pad = [slice(None)] * (len(parent_shape) - consumed)
    for item in key:
        expanded.extend(pad if item is Ellipsis else [item])
    if not ellipsis_count:
        expanded.extend(pad)  # an ellipsis already stood in for the leftover axes
    output_to_parent: dict[int, int] = {}
    selected: list[int] = []
    selected_indices: dict[int, int] = {}
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    out_axis_edges: dict[int, tuple[int, int]] = {}
    parent_axis = 0
    output_axis = 0
    same_rank = True
    for item in expanded:
        if item is None:
            same_rank = False
            output_axis += 1
            continue
        if parent_axis >= len(parent_shape):
            return context.unknown("getitem index rank exceeds the parent rank")
        if isinstance(item, int):
            same_rank = False
            selected.append(parent_axis)
            extent = parent_shape[parent_axis]
            normalized = item + extent if item < 0 else item
            if 0 <= normalized < extent:
                selected_indices[parent_axis] = normalized
            parent_axis += 1
            continue
        if not isinstance(item, slice):
            return context.data_dependent(_unmapped_index_note(item))
        start, _stop, step = item.indices(parent_shape[parent_axis])
        output_to_parent[output_axis] = parent_axis
        edges.append(((step, start), (step, start)))
        if (step, start) != (1, 0):
            out_axis_edges[output_axis] = (step, start)
        parent_axis += 1
        output_axis += 1
    if same_rank and len(edges) == len(parent_shape):
        first_changed = next(
            (axis for axis, edge in enumerate(edges) if edge != ((1, 0), (1, 0))),
            len(edges),
        )
        if first_changed == len(edges):
            return context.passthrough(note="full slices preserve every coordinate")
        return _RuleResult(
            "window_edges",
            {
                "per_axis_edges": edges[first_changed:],
                "exact": True,
                "preserve_non_window_axes": True,
            },
            "basic slicing is an exact affine map",
        )
    return _axis_map_result(
        output_to_parent,
        selected_parent_axes=selected,
        out_axis_edges=out_axis_edges,
        selected_parent_indices=selected_indices,
        note="getitem preserves surviving axes with their exact slice affine maps; "
        "fixed-index axes narrow to the recorded index",
    )


@register_rf_rule("gather")
def gather(context: ReceptiveFieldRuleContext) -> _RuleResult:
    """Map a value-routed gather per operand.

    ``out[..., i, ...] = source[..., index[..., i, ...], ...]`` along the
    gathered dimension: the index operand decides one output element each, so
    it passes through pointwise, while the source operand is read at a position
    only its values know and is enveloped over that whole dimension.
    """

    parents = tuple(context.op.parents)
    shapes = tuple(context.in_shapes)
    if len(parents) != 2 or len(shapes) != 2 or any(shape is None for shape in shapes):
        return context.unknown("gather is missing an operand shape")
    rank = len(context.out_shape)
    if len(shapes[1]) != rank or len(shapes[0]) != rank:
        return context.unknown("gather operand ranks do not match the output rank")
    dim = context.arg("dim", context.arg(0, None))
    if not isinstance(dim, int):
        return context.unknown("gather dimension was not captured")
    axis = dim + rank if dim < 0 else dim
    if not 0 <= axis < rank:
        return context.unknown("gather dimension is out of range")
    source_label, index_label = parents
    index = context.axis_map(
        {other: other for other in range(rank)},
        note="gather reads one index element per output element",
    )
    source = _RuleResult(
        "full",
        {"axes": (axis,), "exact": False},
        "gather reads a value-chosen position along the gathered dimension",
    )
    return _RuleResult(
        "per_parent",
        {
            "by_parent": {source_label: source, index_label: index},
            "default": context.full(exact=False),
        },
        None,
    )
