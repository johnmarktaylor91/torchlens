"""Entity-level receptive-field query view."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from .._selection.graph import _DEFAULT_PROBE_BUDGET, _influence
from .._selection.selection import _find_act_ops, units as _units
from ._alias_geometry import _check_saved_coordinates
from ._errors import (
    AmbiguousInputError,
    ReceptiveFieldError,
    ReceptiveFieldUnavailableError,
)
from ._path import _select_target_descriptor
from ._types import (
    GradReceptiveField,
    GridLayout,
    ReceptiveField,
    ReceptiveFieldAxis,
    ReceptiveFieldBox,
    ReceptiveFieldDirection,
    ReceptiveFieldStatus,
    ReceptiveFieldValidation,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from PIL import Image

    from .._data_classes.op import Op
    from .._selection.selection import Selection
    from ._engine import _ReceptiveFieldSolution
    from ._engine_forward import _ProjectiveFieldSolution


def _optional_callable(module_name: str, function_name: str, feature: str) -> Any:
    """Load an optional receptive-field callable.

    Parameters
    ----------
    module_name:
        Receptive-field module containing the callable.
    function_name:
        Callable name within the module.
    feature:
        Human-readable capability name used in the unavailable diagnostic.

    Returns
    -------
    Any
        Imported callable.

    Raises
    ------
    ReceptiveFieldUnavailableError
        If the backing capability is not importable in this installation.
    """

    try:
        module = import_module(module_name, package=__package__)
        return getattr(module, function_name)
    except (AttributeError, ImportError) as exc:
        raise ReceptiveFieldUnavailableError(
            f"Receptive-field {feature} is not available in this installation."
        ) from exc


def _module_regions(trace: Any, item: object) -> list[object]:
    """Return the regions one ``within`` item stands for.

    A string that names no op, layer or io role but is a module address (or a
    module pass label) stands for that module's output ops, read through
    ``trace.modules``; ``Module`` and ``ModuleCall`` records are read the same
    way. Every other region passes through unchanged.
    """

    record = item
    if isinstance(item, str):
        if _find_act_ops(trace, item) or item not in trace.modules:
            return [item]
        record = trace.modules[item]
    if hasattr(record, "__selection__"):
        return [item]
    if hasattr(record, "calls"):
        return [label for call in record.calls.values() for label in call.output_ops]
    output_ops = getattr(record, "output_ops", None)
    return [item] if output_ops is None else list(output_ops)


def _module_outputs(trace: Any, within: object | None) -> list[object] | None:
    """Replace module addresses and module records in ``within`` by their output ops."""

    if within is None:
        return None
    items = list(within) if isinstance(within, (list, tuple, set, frozenset)) else [within]
    return [region for item in items for region in _module_regions(trace, item)]


class ReceptiveFieldView:
    """Lazy query surface for one operation's per-input receptive fields.

    Examples
    --------
    >>> trace = tl.trace(model, x)
    >>> view = trace["conv2d_2_3"].receptive_field
    >>> (isinstance(view, ReceptiveFieldView), view.size)
    (True, (5, 5))
    >>> view.at((4, 4)).exact
    True
    """

    __slots__ = ("_op", "_solution", "_direction", "per_input")

    def __init__(
        self,
        op: Op,
        solution: _ReceptiveFieldSolution | _ProjectiveFieldSolution,
        direction: ReceptiveFieldDirection = ReceptiveFieldDirection.RECEPTIVE,
    ) -> None:
        """Initialize an operation view from one trace-owned solution.

        Parameters
        ----------
        op:
            Target operation.
        solution:
            Current whole-trace geometric solution.
        """

        self._op = op
        self._solution = solution
        self._direction = direction
        self.per_input: Mapping[str, ReceptiveField] = solution.per_op.get(op.label, {})

    @classmethod
    def projective(cls, op: Op) -> ReceptiveFieldView:
        """Build the source-anchored projective sibling view.

        Parameters
        ----------
        op:
            Source operation whose output grid owns ``unit`` coordinates.

        Returns
        -------
        ReceptiveFieldView
            Projective view targeting all reachable model outputs by default.
        """

        from ._engine_forward import solve_projective  # deferred: cycle receptive_field

        return cls(
            op,
            solve_projective(op.source_trace, op.source_trace.output_ops),
            ReceptiveFieldDirection.PROJECTIVE,
        )

    def _direction_for(
        self, direction: ReceptiveFieldDirection | str | None
    ) -> ReceptiveFieldDirection:
        """Resolve a per-call direction without changing the view's binding."""

        return self._direction if direction is None else ReceptiveFieldDirection(direction)

    def _projective_solution(self, target: object | None) -> _ProjectiveFieldSolution:
        """Return a target-anchored solution for a projective query."""

        from ._engine_forward import solve_projective  # deferred: cycle receptive_field
        from ._path import resolve_graph_point  # deferred: cycle receptive_field

        if target is None:
            return (
                cast("_ProjectiveFieldSolution", self._solution)
                if self._direction is ReceptiveFieldDirection.PROJECTIVE
                else solve_projective(self._op.source_trace, self._op.source_trace.output_ops)
            )
        return solve_projective(
            self._op.source_trace, (resolve_graph_point(self._op.source_trace, target),)
        )

    def __getitem__(self, key: str | Op) -> ReceptiveField:
        """Return a descriptor by exact IO role or model-input operation.

        Parameters
        ----------
        key:
            Exact ``per_input`` key or graph-native input operation.

        Returns
        -------
        ReceptiveField
            Descriptor for the selected reachable input.

        Raises
        ------
        KeyError
            If the input is not reachable from the target operation.
        """

        if isinstance(key, str):
            return self.per_input[key]
        for descriptor in self.per_input.values():
            if descriptor.input_op_label == key.label:
                return descriptor
        raise KeyError(key)

    def _descriptor(self, input_op: Op | str | None = None) -> ReceptiveField:
        """Resolve one descriptor and reject ambiguous convenience access.

        Parameters
        ----------
        input_op:
            Optional exact IO role or graph endpoint operation.

        Returns
        -------
        ReceptiveField
            Selected descriptor.

        Raises
        ------
        AmbiguousInputError
            If this is a receptive view, no input is selected, and several
            are reachable.
        AmbiguousTargetError
            If this is a projective view, no target is selected, and several
            are reachable without one being the primary output beside caches.
        ReceptiveFieldError
            If no endpoint is reachable or the requested one is not reachable.
        """

        projective = self._direction is ReceptiveFieldDirection.PROJECTIVE
        if input_op is None:
            if len(self.per_input) > 1:
                roles = ", ".join(self.per_input)
                if projective:
                    order = cast("_ProjectiveFieldSolution", self._solution).target_labels
                    return _select_target_descriptor(self.per_input, None, order, self._op.label)
                raise AmbiguousInputError(
                    f"Target {self._op.label!r} has multiple reachable inputs: {roles}. "
                    "Select one with view[input_op] or input_op=<io_role>."
                )
            if not self.per_input:
                if projective:
                    raise ReceptiveFieldError(
                        f"Source {self._op.label!r} has no reachable model output."
                    )
                raise ReceptiveFieldError(
                    f"Target {self._op.label!r} has no reachable model input."
                )
            return next(iter(self.per_input.values()))
        try:
            return self[input_op]
        except KeyError as exc:
            identity = input_op if isinstance(input_op, str) else input_op.label
            if projective:
                raise ReceptiveFieldError(
                    f"Target {identity!r} is not reachable from source {self._op.label!r}."
                ) from exc
            raise ReceptiveFieldError(
                f"Input {identity!r} is not reachable from target {self._op.label!r}."
            ) from exc

    @property
    def status(self) -> ReceptiveFieldStatus | Mapping[str, ReceptiveFieldStatus]:
        """Return the field status, one per endpoint when several are reachable.

        A status classifies each reachable endpoint on its own, so a view with
        several reachable targets (projective) or inputs (receptive) answers
        for every one instead of refusing: a read-only mapping from the
        endpoint's IO role (the ``per_input`` keys) to its status. A projective
        view of a GPT-2 activation, for example, reaches ``output.logits`` and
        the cached keys and values of every later block. The geometry
        accessors (``size``, ``jump``, ``center0``, ``axes``, ``axis_roles``)
        still need one endpoint selected with ``view[role]``.

        Returns
        -------
        ReceptiveFieldStatus or Mapping[str, ReceptiveFieldStatus]
            The status for the only reachable endpoint, or the per-endpoint
            mapping in reachability order when there are several.

        Raises
        ------
        ReceptiveFieldError
            If no endpoint is reachable.
        """

        if len(self.per_input) > 1:
            return MappingProxyType(
                {role: descriptor.status for role, descriptor in self.per_input.items()}
            )
        return self._descriptor().status

    @property
    def axes(self) -> tuple[ReceptiveFieldAxis, ...] | None:
        """Return axes for the only reachable input."""

        return self._descriptor().axes

    @property
    def size(self) -> tuple[int, ...]:
        """Return window sizes for the only reachable input."""

        return self._descriptor().size

    @property
    def jump(self) -> tuple[Fraction, ...]:
        """Return effective jumps for the only reachable input."""

        return self._descriptor().jump

    @property
    def center0(self) -> tuple[Fraction, ...]:
        """Return output-zero centers for the only reachable input."""

        return self._descriptor().center0

    @property
    def axis_roles(self) -> GridLayout:
        """Return the derived layout for the only reachable input."""

        return self._descriptor().axis_roles

    def _center_unit(self, descriptor: ReceptiveField) -> tuple[int, ...]:
        """Return windowed-axis midpoint coordinates for the ``"center"`` selector.

        The midpoint is taken in this view operation's own output grid, which is
        the coordinate space that ``unit`` addresses for both receptive and
        projective queries. Shared by both directions so ``"center"`` is honored
        identically wherever ``at`` accepts it.
        """

        _check_saved_coordinates(descriptor)
        if descriptor.axes is None:
            raise ReceptiveFieldError("Geometric axes are unavailable; use .probe_grad() instead.")
        output_axes = sorted(
            cast(int, axis.output_axis) for axis in descriptor.axes if axis.kind == "windowed"
        )
        return tuple(int(self._op.shape[axis]) // 2 for axis in output_axes)

    def at(
        self,
        unit: tuple[int, ...] | Literal["center"],
        *,
        input_op: Op | str | None = None,
        source: object | None = None,
        direction: ReceptiveFieldDirection | str | None = None,
        target: object | None = None,
        clip: bool = True,
    ) -> ReceptiveFieldBox:
        """Return geometric source bounds for one windowed-grid output unit.

        Parameters
        ----------
        unit:
            Windowed-axis coordinates, or ``"center"`` for their midpoint.
            Coordinates must be non-negative and in range; unlike ``.probe_grad()``
            and ``.check()``, negative indices are rejected rather than wrapped.
        input_op:
            Optional exact IO role or model-input operation.
        source:
            Optional ancestor graph point. When given, the returned box is in the
            SOURCE operation's output-grid coordinate space (not this operation's).
        direction:
            Optional per-call receptive/projective direction override. ``None``
            uses the view's bound direction.
        target:
            Descendant graph point or output IO role for a projective query (not with
            ``source``); ``None`` picks the primary output when the other targets are caches.
        clip:
            Whether bounds are clipped to captured input extents.

        Returns
        -------
        ReceptiveFieldBox
            Per-unit theoretical and clipped receptive-field bounds.
        """

        resolved_direction = self._direction_for(direction)
        if input_op is not None and source is not None:
            raise TypeError("input and source cannot be supplied together.")
        if resolved_direction is ReceptiveFieldDirection.PROJECTIVE:
            if input_op is not None or source is not None:
                raise TypeError("Projective queries select their far endpoint with target=.")
            from ._forward_query import box_for_source_unit

            projective_solution = self._projective_solution(target)
            source_unit: Sequence[int]
            if unit == "center":
                descriptors = projective_solution.per_op.get(self._op.label)
                if not descriptors:
                    raise ReceptiveFieldError(
                        f"No projective-field solution is available from source {self._op.label!r}."
                    )
                proj_descriptor = _select_target_descriptor(
                    descriptors, cast("Op | str | None", target), projective_solution.target_labels
                )
                source_unit = self._center_unit(proj_descriptor)
            else:
                source_unit = cast(Sequence[int], unit)
            return box_for_source_unit(
                projective_solution,
                self._op,
                source_unit,
                target=cast("Op | str | None", target),
                clip=clip,
            )
        if target is not None:
            if source is not None:
                raise TypeError("source and target cannot be supplied together.")
            source = target

        from . import _engine  # deferred: cycle receptive_field
        from ._path import require_path, resolve_graph_point  # deferred: cycle receptive_field
        from ._query import box_for_unit  # deferred: cycle receptive_field

        source_op: Op | None = None
        solution = self._solution
        selected_input = input_op
        if source is not None:
            source_op = resolve_graph_point(self._op.source_trace, source)
            require_path(source_op, self._op, "receptive")
            solution = _engine.solve_from(self._op.source_trace, source_op)
            selected_input = None

        selected: tuple[int, ...]
        if unit == "center":
            descriptors = solution.per_op.get(self._op.label, {})
            descriptor = (
                self._descriptor(selected_input)
                if source_op is None
                else next(
                    (
                        item
                        for item in descriptors.values()
                        if item.input_op_label == source_op.label
                    ),
                    None,
                )
            )
            if descriptor is None:
                if source_op is None:
                    raise ReceptiveFieldError(
                        f"No receptive-field descriptor is available for target {self._op.label!r}."
                    )
                raise ReceptiveFieldError(
                    f"Source {source_op.label!r} is not reachable from target {self._op.label!r}."
                )
            selected = self._center_unit(descriptor)
        else:
            selected = unit
        return box_for_unit(
            cast("_ReceptiveFieldSolution", solution),
            self._op,
            selected,
            input_op=selected_input,
            source=source_op,
            clip=clip,
        )

    def of(
        self,
        units: Iterable[tuple[int, ...] | int] | torch.Tensor,
        *,
        within: object | None = None,
        method: Literal["geometric", "gradient"] = "geometric",
        probe_budget: int = _DEFAULT_PROBE_BUDGET,
    ) -> Selection:
        """Return the field of a SET of this operation's units as a selection.

        The many-unit form beside :meth:`at`: the union of the units' fields
        (projective: what they reach; receptive: what reaches them) at every
        site of ``within``.

        Parameters
        ----------
        units:
            What ``tl.units(site, indices)`` takes as ``indices``, over this
            operation's FULL output shape (batch and channel included, unlike
            ``.at()``'s windowed-axis coordinates): a bool mask, or an iterable
            of coordinate tuples.
        within:
            Where the answer lives: one region or a list of them (an op or layer
            label, a module address such as ``"layer3"``, an ``Op``, ``Layer``,
            ``Module`` or ``ModuleCall``, or any selection). ``None`` means the
            model outputs for a projective view and the model inputs for a
            receptive view.
        method:
            ``"geometric"`` (the field engine's index geometry, the default) or
            ``"gradient"`` (one autograd probe per unit and site; needs a trace
            captured with ``backward_ready=True`` and ``save_mode="reference"``).
            Through a fused kernel with no second derivative (fused attention)
            a projective probe instead runs one backward pass per element of
            the site, and only for a site of at most ``probe_budget`` elements.
        probe_budget:
            Most autograd probes (units times sites) ``"gradient"`` may run.

        Returns
        -------
        Selection
            Bound to this trace, one entry per ``within`` site, usable in
            ``trace.do``, ``trace.subgraph`` and ``& | - ~``; each entry's
            ``provenance`` states ``relation``, ``basis`` and ``field_status``.

        Raises
        ------
        SelectionError
            ``influence_geometry_unavailable`` when a site pair has no per-unit
            geometry (use ``method="gradient"``), ``influence_probe_budget``
            when the gradient method would exceed ``probe_budget``, and
            ``selection_unresolvable`` for a seed or region that does not
            resolve on this trace.
        """

        return self._units_field(units, within, method=method, probe_budget=probe_budget)

    def _units_field(self, units: Any, within: object | None, **options: Any) -> Selection:
        """Resolve :meth:`of`'s influence query (``method``, ``probe_budget``) on this trace."""

        trace = self._op.source_trace
        query = _influence(
            _units(self._op.label, units),
            _module_outputs(trace, within),
            direction=self._direction.value,
            **options,
        )
        return query._resolve(trace)

    def probe_grad(
        self,
        unit: tuple[int, ...],
        *,
        input_op: Op | str | None = None,
        source: object | None = None,
        direction: ReceptiveFieldDirection | str | None = None,
        target: object | None = None,
        atol: float = 0.0,
        rtol: float = 0.0,
        retain_graph: bool = False,
    ) -> GradReceptiveField | Mapping[str, GradReceptiveField]:
        """Probe empirical influence for one complete output-element index.

        Parameters
        ----------
        unit:
            Complete target output-element index.
        input_op:
            Optional exact IO role or model-input operation.
        source:
            Reserved ancestor graph point for layer-to-layer receptive probes.
        direction:
            Optional per-call receptive/projective direction override. ``None``
            uses the view's bound direction.
        target:
            Descendant graph point or output IO role for a projective query (not with
            ``source``); ``None`` picks the primary output when the other targets are caches.
        atol, rtol:
            Non-negative gradient support thresholds.
        retain_graph:
            Whether autograd should retain saved graph buffers.

        Returns
        -------
        GradReceptiveField or Mapping[str, GradReceptiveField]
            One selected result, or the mapping over all reachable inputs.
        """

        resolved_direction = self._direction_for(direction)

        if input_op is not None and source is not None:
            raise TypeError("input and source cannot be supplied together.")
        if resolved_direction is ReceptiveFieldDirection.PROJECTIVE:
            if input_op is not None or source is not None:
                raise TypeError("Projective queries select their far endpoint with target=.")
            projective_gradient = _optional_callable(
                "._gradient_forward", "projective_gradient_for_unit", "projective gradient support"
            )
            return cast(
                GradReceptiveField | Mapping[str, GradReceptiveField],
                projective_gradient(
                    self._op, unit, target=target, atol=atol, rtol=rtol, retain_graph=retain_graph
                ),
            )
        from ._gradient import gradient_for_unit  # deferred: cycle receptive_field

        if target is not None:
            if source is not None:
                raise TypeError("source and target cannot be supplied together.")
            source = target
        if source is not None:
            return cast(
                GradReceptiveField | Mapping[str, GradReceptiveField],
                cast(Any, gradient_for_unit)(
                    self._op,
                    unit,
                    source=source,
                    atol=atol,
                    rtol=rtol,
                    retain_graph=retain_graph,
                ),
            )
        return gradient_for_unit(
            self._op,
            unit,
            input_op=input_op,
            atol=atol,
            rtol=rtol,
            retain_graph=retain_graph,
        )

    def check(
        self,
        unit: tuple[int, ...],
        *,
        input_op: Op | str | None = None,
        source: object | None = None,
        direction: ReceptiveFieldDirection | str | None = None,
        target: object | None = None,
        atol: float = 0.0,
        rtol: float = 0.0,
        retain_graph: bool = False,
    ) -> ReceptiveFieldValidation:
        """Cross-check geometry against gradients for one complete output index.

        Parameters
        ----------
        unit:
            Complete target output-element index.
        input_op:
            Optional exact IO role or model-input operation.
        source:
            Optional ancestor graph point for layer-to-layer receptive validation.
        direction:
            Receptive or projective containment direction.
        target:
            Optional descendant graph point, or output IO role, for projective validation.
        atol, rtol:
            Accepted for compatibility and ignored. Validation always uses exact
            finite nonzero gradient support.
        retain_graph:
            Keep the armed autograd graph alive after the check. The default
            ``False`` FREES the graph, exactly like ``gradient()``'s default:
            call with ``retain_graph=True`` (or re-capture) when a later
            ``gradient(..., retain_graph=True)`` or second check must run on
            the same armed capture.

        Returns
        -------
        ReceptiveFieldValidation
            Tri-state containment result.
        """

        resolved_direction = self._direction_for(direction)
        if input_op is not None and source is not None:
            raise TypeError("input and source cannot be supplied together.")
        check_for_unit = _optional_callable("._validation", "check_for_unit", "validation")
        return cast(
            ReceptiveFieldValidation,
            check_for_unit(
                self._op,
                unit,
                input_op=input_op,
                source=source,
                direction=resolved_direction,
                target=target,
                atol=atol,
                rtol=rtol,
                retain_graph=retain_graph,
            ),
        )

    def center_unit(
        self,
        *,
        batch_index: int | None = None,
        input_op: Op | str | None = None,
    ) -> tuple[int, ...]:
        """Resolve the complete centered output index without guessing a sample.

        Parameters
        ----------
        batch_index:
            Required index for the derived batch-like output axis.
        input_op:
            Optional exact IO role or model-input operation.

        Returns
        -------
        tuple[int, ...]
            Complete output-element index suitable for gradient-based methods.

        Raises
        ------
        ReceptiveFieldError
            If batch semantics are unknown or ``batch_index`` is invalid or omitted.
        """

        descriptor = self._descriptor(input_op)
        state = self._solution.states.get((self._op.label, descriptor.io_role))
        if state is None or state.axes is None or state.batch_axis is None:
            raise ReceptiveFieldError(
                f"The derived layout for {self._op.label!r} cannot establish a batch-like axis."
            )
        batch_state = state.axes[state.batch_axis]
        batch_output_axis = batch_state.output_axis
        if batch_output_axis is None:
            raise ReceptiveFieldError(
                f"The derived layout for {self._op.label!r} cannot map its batch-like axis "
                "to the output."
            )
        if batch_index is None:
            raise ReceptiveFieldError(
                f"batch_index is required for batched target {self._op.label!r}."
            )
        batch_extent = int(self._op.shape[batch_output_axis])
        if isinstance(batch_index, bool) or not isinstance(batch_index, int):
            raise ReceptiveFieldError("batch_index must be an integer.")
        if batch_index < 0 or batch_index >= batch_extent:
            raise ReceptiveFieldError(
                f"batch_index {batch_index} is out of bounds for extent {batch_extent}."
            )
        result = [int(extent) // 2 for extent in self._op.shape]
        result[batch_output_axis] = batch_index
        return tuple(result)

    def show(
        self,
        unit: tuple[int, ...] | None = None,
        *,
        input_op: Op | str | None = None,
        direction: ReceptiveFieldDirection | str | None = None,
        target: object | None = None,
        image: object | None = None,
        grad: bool = False,
        retain_graph: bool = False,
        plane: object | None = None,
        box_color: str = "#FF3B30",
        alpha: float = 0.6,
        cmap: str = "magma",
    ) -> Image.Image:
        """Render an input-space receptive-field overlay.

        Parameters
        ----------
        unit:
            Optional complete target output-element index.
        input_op:
            Optional exact IO role or model-input operation.
        direction:
            Optional per-call receptive/projective direction override. ``None``
            uses the view's bound direction.
        target:
            Optional descendant graph point, or output IO role, naming the far
            endpoint of a projective overlay.
        image:
            Optional source image override.
        grad:
            Whether to include empirical gradient magnitude.
        retain_graph:
            Whether the empirical gradient probe retains autograd buffers, so
            repeated ``show(grad=True)`` or later ``gradient()`` calls over
            the same captured graph stay possible.
        plane:
            Required plane selector for three-dimensional inputs.
        box_color:
            Geometric-box overlay color.
        alpha:
            Overlay opacity.
        cmap:
            Gradient heatmap colormap.

        Returns
        -------
        PIL.Image.Image
            Rendered input-space overlay.
        """

        show = _optional_callable("._viz", "show", "visualization")

        return cast(
            "Image.Image",
            show(
                self,
                unit,
                input_op=input_op,
                direction=self._direction_for(direction),
                target=target,
                image=cast("Image.Image | None", image),
                grad=grad,
                retain_graph=retain_graph,
                plane=cast("tuple[int, int] | None", plane),
                box_color=box_color,
                alpha=alpha,
                cmap=cmap,
            ),
        )


__all__ = ["ReceptiveFieldView"]
