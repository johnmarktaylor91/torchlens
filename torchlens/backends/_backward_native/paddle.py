"""Native backward capture on Paddle: the dygraph grad-node graph, walked from the loss.

Paddle's eager mode builds one grad node per differentiable call
(``Tensor.grad_fn``: ``name()``, a stable ``node_ptr()`` and ``next_functions``
in gradient-slot order). Before the backward runs, the graph is walked from the
loss; during it, ``GradNodeBase._register_post_hook`` reports each executed node
once with (outgoing gradient per input slot, incoming gradient per output slot),
and tensor hooks report the summed gradient of every recorded tensor.

Records keep PyTorch's meanings (``backends/_backward_neutral.py``): one
``GradFn`` per grad node, named by Paddle's own rule name (``MatmulGradNode``,
``GradNodeAccumulation``, ``GradNodePyLayer_<name>``); one ``GradFnCall`` per
observed execution; ``Op.grad`` from the tensor hooks; parameter gradients by
address. Each recorded op's call carries, as the backward validator reads it
(``validation/_backward_neutral.py``), the incoming gradient per output slot
and the outgoing gradient per labelled parent occurrence. A forward op whose
Paddle backward spans several nodes (``F.linear`` runs matmul and add) keeps one
``GradFn`` per node; the op's own node carries the op's outgoing gradients,
read at the inner node that sends each one. Timing, peak memory and engine
flags that Paddle does not report stay ``None``.

Paddle 3.3 cannot return a list-valued input slot from a post hook (``concat``,
``stack``, ``add_n``), so those nodes get no post hook: their incoming gradients
come from their output tensors' hooks and their outgoing gradient to a list
element from that element's tensor hook, which is exact when the element has no
other consumer. Otherwise the pass is refused, naming the binding.

Hook contract (the Paddle capture adds the calls; ``session`` is its capture
session, the trace under construction):

1. ``with backward_ready_scope(session) as scope:`` around the forward; it sets
   ``session.paddle_backward = scope``.
2. ``scope.note(label_raw, tensor)`` wherever the capture labels a tensor
   (``tensor_store.set_label``): model inputs and every emitted op output. It
   keeps the tensor's grad node and installs one tensor hook.
3. ``scope.output = output`` with the model's live return value, then, after the
   trace's ops are materialized, ``retain_backward_state(trace, session)``.
4. ``record_backward(trace, loss)``: ``loss`` is a scalar Paddle tensor computed
   from the live output, a callable mapping that output to one, or ``None`` when
   the output is the scalar loss.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ... import _state
from ..._ir.capture_events import CaptureEvents
from ..._ir.events import (
    BackwardPassEnd,
    BackwardPassStart,
    GradFnDiscovered,
    GradFnFired,
    OpGradObserved,
    ParamGradObserved,
)
from ...errors import RunCapabilityUnavailableError
from .._backward_neutral import (
    PayloadPolicy,
    journal_backward_event,
    next_backward_pass_index,
    set_pass_roots,
)
from .._replay_adapters import paddle as adapter
from .._replay_adapters._trace_sidecars import _paddle_captures
from . import _retained_capture_events
from ._paddle_nodes import (
    ACCUMULATION,
    LIST_SLOT_NODES,
    UNKNOWN,
    Edge,
    Unavailable,
    alignments,
    copy_grad,
    copy_group,
    frontier,
    is_differentiable,
    next_nodes,
    node_name,
    node_ptr,
    route,
    walk_nodes,
)

__all__ = (
    "PAYLOADS",
    "BackwardScope",
    "backward_ready_scope",
    "record_backward",
    "retain_backward_state",
)

_CODE = "run_capability_unavailable"  # RunnableErrorCode.RUN_CAPABILITY_UNAVAILABLE
_DETECTION_STAGE = "native_backward_capture"

STATE_KEY = "_paddle_backward_state"
"""``trace.__dict__`` key of the retained backward state."""

NODE_BINDINGS = ("name", "next_functions", "node_ptr", "_register_post_hook")
"""Grad-node methods the record needs (feature detection, never version parsing)."""

_BACKWARD_KWARGS = frozenset({"retain_graph"})


def _nbytes(value: Any) -> int | None:
    """Bytes of a Paddle tensor (it has no ``nbytes``)."""

    numel, size = getattr(value, "numel", None), getattr(value, "element_size", None)
    if not callable(numel) or not callable(size):
        return None
    return int(numel()) * int(size())


def _retained_refs(raw: Any, transformed: Any, *, raw_memory: int | None) -> list[tuple[Any, int]]:
    """Charge each retained gradient payload once, keyed by identity."""

    refs: list[tuple[Any, int]] = []
    for value, memory in ((raw, raw_memory), (transformed, None)):
        if value is not None:
            refs.append((("id", id(value)), int(memory or _nbytes(value) or 0)))
    return refs


PAYLOADS = PayloadPolicy(memory_of=_nbytes, retained_refs=_retained_refs)
"""How the neutral fold reads Paddle gradient payloads."""


@dataclass
class _Recorder:
    """What one backward pass reported through the hooks."""

    tensor_grads: dict[str, Any] = field(default_factory=dict)
    tensor_times: dict[str, float] = field(default_factory=dict)
    param_grads: dict[str, Any] = field(default_factory=dict)
    param_times: dict[str, float] = field(default_factory=dict)
    fires: dict[int, tuple[float, tuple[Any, ...], tuple[Any, ...]]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass(eq=False)
class BackwardScope:
    """Grad nodes and tensor hooks of one Paddle capture.

    Attributes
    ----------
    output:
        The model's live return value, set by the capture.
    nodes:
        Raw label to the grad node of the tensor carrying it (``None`` for a
        tensor Paddle does not differentiate, or a leaf).
    leaves:
        Raw labels of differentiable leaf tensors (model inputs).
    """

    output: Any = None
    nodes: dict[str, Any] = field(default_factory=dict)
    leaves: set[str] = field(default_factory=set)
    handles: list[Any] = field(default_factory=list)
    hooked_nodes: set[int] = field(default_factory=set)
    recorder: _Recorder | None = None

    def note(self, label_raw: str, tensor: Any) -> None:
        """Keep ``tensor``'s grad node and hook its gradient, once per label."""

        if label_raw in self.nodes or not hasattr(tensor, "register_hook"):
            return
        if not is_differentiable(tensor):
            # Paddle gives even integer and stop_gradient tensors an accumulation
            # node; no gradient reaches them, so they own no slot.
            self.nodes[label_raw] = None
            return
        node = getattr(tensor, "grad_fn", None)
        self.nodes[label_raw] = node
        if node is None or node_name(node) == ACCUMULATION:
            self.leaves.add(label_raw)
        with _state.pause_logging():
            self.handles.append(tensor.register_hook(self._tensor_hook(label_raw, "tensor")))

    def _tensor_hook(self, key: str, kind: str) -> Callable[[Any], None]:
        """Create a weakly bound hook recording tensor or parameter gradients during a pass."""

        ref = weakref.ref(self)

        def hook(grad: Any) -> None:
            """Copy this gradient and its timestamp into the live scope's active recorder."""

            scope = ref()
            recorder = None if scope is None else scope.recorder
            if recorder is not None:
                grads = recorder.tensor_grads if kind == "tensor" else recorder.param_grads
                times = recorder.tensor_times if kind == "tensor" else recorder.param_times
                grads[key] = copy_grad(grad)
                times[key] = time.time()

        return hook

    def hook_node(self, node: Any) -> None:
        """Install the post hook on ``node`` once; it reports only while recording."""

        ptr = node_ptr(node)
        if ptr in self.hooked_nodes:
            return
        ref = weakref.ref(self)

        def hook(grad_in: Any, grad_out: Any) -> list[Any]:
            """Record the node's first firing, preserving gradients and collecting copy errors."""

            scope = ref()
            recorder = None if scope is None else scope.recorder
            if recorder is not None:
                try:
                    recorder.fires.setdefault(
                        ptr, (time.time(), copy_group(grad_in), copy_group(grad_out))
                    )
                except Exception as error:  # noqa: BLE001 - a raise would break run_backward
                    recorder.errors.append(f"{node_name(node)}: {error!r}")
            return list(grad_in)

        node._register_post_hook(hook)
        self.hooked_nodes.add(ptr)


@contextmanager
def backward_ready_scope(session: Any) -> Iterator[BackwardScope]:
    """Open the backward scope for one capture; the capture calls ``scope.note``."""

    scope = BackwardScope()
    session.paddle_backward = scope
    yield scope


@dataclass
class _Site:
    """One recorded call: its output slot labels and tensor input leaves."""

    capture: Any
    slots: tuple[str, ...]


@dataclass
class _Retained:
    """The capture's backward state, kept on the trace."""

    scope: BackwardScope
    sites: dict[int, _Site]
    labelled_uses: dict[str, int]
    params: dict[str, Any]
    final_labels: dict[str, str]


def _sites(trace: Any, scope: BackwardScope) -> tuple[dict[int, _Site], dict[str, int]]:
    """Map each recorded call's grad node to its site; count each label's uses."""

    sites: dict[int, _Site] = {}
    uses: dict[str, int] = {}
    for capture in _paddle_captures(trace):
        for leaf in capture.tensor_inputs:
            if leaf.label is not None:
                uses[leaf.label] = uses.get(leaf.label, 0) + 1
        site = adapter._site(trace, capture)
        if site is None:
            continue
        node = scope.nodes.get(site.slot_labels[0])
        if node is not None and node_name(node) != ACCUMULATION:
            sites.setdefault(node_ptr(node), _Site(capture, site.slot_labels))
    for op in trace._layer_list:
        if getattr(op, "is_output", False):
            raw = str(getattr(op, "_label_raw", op.layer_label))
            uses[raw] = uses.get(raw, 0) + 1
    return sites, uses


def _params(trace: Any) -> dict[str, Any]:
    """Live parameter tensors by address, as the captures hold them."""

    params: dict[str, Any] = {}
    for capture in _paddle_captures(trace):
        for leaf in capture.tensor_inputs:
            live = capture.param_inputs.get(tuple(leaf.path))
            if leaf.param_address is not None and live is not None:
                params.setdefault(leaf.param_address, live)
    return params


def retain_backward_state(trace: Any, session: Any) -> None:
    """Keep the capture's grad nodes and live output on ``trace`` for :func:`record_backward`."""

    scope = getattr(session, "paddle_backward", None)
    if scope is None:
        return
    sites, uses = _sites(trace, scope)
    finals = {
        str(getattr(op, "_label_raw", op.layer_label)): op.layer_label for op in trace._layer_list
    }
    trace.__dict__[STATE_KEY] = _Retained(scope, sites, uses, _params(trace), finals)
    if _retained_capture_events(trace) is None:
        # The capture releases its forward stream after materializing; backward
        # passes journal into a fresh stream that extends the projection.
        trace._capture_events = CaptureEvents.detached_from(trace)


def _loss_tensor(state: _Retained, loss: Any) -> Any:
    """``loss`` as given, the live output for ``None``, or the callable applied to it."""

    import paddle

    if loss is None:
        return state.scope.output
    if callable(loss) and not isinstance(loss, paddle.Tensor):
        if state.scope.output is None:
            raise Unavailable("the capture kept no live output to pass to the loss callable")
        return loss(state.scope.output)
    return loss


def _resolve_loss(state: _Retained, loss: Any) -> Any:
    """The scalar Paddle loss tensor connected to the captured graph."""

    import paddle

    loss = _loss_tensor(state, loss)
    scalar = isinstance(loss, paddle.Tensor) and int(loss.numel()) == 1
    if not scalar or not is_differentiable(loss):
        raise Unavailable(
            "the loss must be a differentiable float scalar Paddle tensor, or a callable "
            "mapping the model's output to one"
        )
    root = loss.grad_fn
    if root is None:
        raise Unavailable("the loss has no grad node, so it is not connected to the captured graph")
    missing = [name for name in NODE_BINDINGS if not hasattr(root, name)]
    if missing:
        raise Unavailable(
            f"this Paddle's grad nodes lack {', '.join(missing)} "
            "(paddle.base.libpaddle.GradNodeBase), so the backward graph cannot be walked"
        )
    return loss


def _has_list_slot(site: _Site | None, node: Any) -> bool:
    """Detect a list-valued input from captured leaf paths or a known native rule name."""

    if site is None:
        return node_name(node) in LIST_SLOT_NODES
    return any(len(tuple(leaf.path)) > 2 for leaf in site.capture.tensor_inputs)


def _expected(state: _Retained, site: _Site, leaf: Any) -> Any:
    """What grad node a tensor input should reach: a node, ``ACCUMULATION``, ``None`` or ``UNKNOWN``.

    An input the capture never labelled (the output of an op it did not wrap)
    is ``UNKNOWN``: it may or may not own a gradient slot.
    """

    if leaf.label is not None:
        if leaf.label in state.scope.leaves:
            return ACCUMULATION
        return state.scope.nodes.get(leaf.label)
    if leaf.param_address is None:
        return UNKNOWN
    live = site.capture.param_inputs.get(tuple(leaf.path))
    if live is not None and is_differentiable(live):
        return ACCUMULATION
    return None


def _align(state: _Retained, site: _Site, edges: list[Edge]) -> list[Edge | None]:
    """One edge (or ``None``) per tensor input, in call order; refuses when they disagree.

    Unlabelled inputs may or may not own a slot, so every consistent alignment
    is tried; two that route a gradient to different labelled inputs or
    parameters leave the slots ambiguous and are refused.
    """

    wants = [_expected(state, site, leaf) for leaf in site.capture.tensor_inputs]
    known = [index for index, want in enumerate(wants) if want is not UNKNOWN]
    found: dict[tuple[int | None, ...], tuple[int | None, ...]] = {}
    for alignment in alignments(wants, edges):
        routes = tuple(route(edges, alignment[index]) for index in known)
        found.setdefault(routes, alignment)
        if len(found) > 1:
            raise Unavailable(
                f"the grad slots of {site.slots[0]!r} can be matched to its recorded inputs "
                "in more than one way, because some of its inputs come from ops the capture "
                "did not record"
            )
    if not found:
        raise Unavailable(
            f"the grad slots of {site.slots[0]!r} do not line up with its recorded inputs"
        )
    (alignment,) = found.values()
    return [None if index is None else edges[index] for index in alignment]


@dataclass
class _Plan:
    """The walked graph and how each node maps to the trace."""

    nodes: dict[int, Any]
    op_nodes: dict[int, _Site] = field(default_factory=dict)
    aligned: dict[int, list[Edge | None]] = field(default_factory=dict)
    leaf_of: dict[int, tuple[str, str]] = field(default_factory=dict)
    input_slot: dict[tuple[int, int], int] = field(default_factory=dict)


def _note_leaves(plan: _Plan, site: _Site, aligned: list[Edge | None]) -> None:
    """Name each accumulation node the op reaches by the input or parameter it belongs to."""

    for leaf, edge in zip(site.capture.tensor_inputs, aligned, strict=True):
        target = None if edge is None else edge.target
        if target is None or node_name(target) != ACCUMULATION:
            continue
        if leaf.label is None and leaf.param_address is None:
            continue
        key = ("param", str(leaf.param_address)) if leaf.label is None else ("input", leaf.label)
        plan.leaf_of.setdefault(node_ptr(target), key)


def _plan(state: _Retained, root: Any) -> _Plan:
    """Walk from the loss, align every recorded op's slots and install the post hooks."""

    plan = _Plan(walk_nodes(root))
    order = [ptr for ptr in plan.nodes if ptr in state.sites]
    owned = set(order)
    for ptr in order:
        site = state.sites[ptr]
        edges, inner = frontier(plan.nodes[ptr], owned)
        aligned = _align(state, site, edges)
        plan.op_nodes[ptr], plan.aligned[ptr] = site, aligned
        _note_leaves(plan, site, aligned)
        if not inner:
            for position, edge in enumerate(aligned):
                if edge is not None:
                    plan.input_slot[(ptr, edge.index)] = position
    for ptr, node in plan.nodes.items():
        if node_name(node) != ACCUMULATION and not _has_list_slot(plan.op_nodes.get(ptr), node):
            state.scope.hook_node(node)
    return plan


def _slot_value(plan: _Plan, recorder: _Recorder, edge: Edge) -> Any:
    """The gradient ``edge.node`` sent along ``edge``, read from its post hook.

    The post hook reports one entry per forward input slot, while
    ``next_functions`` leaves out inputs Paddle never differentiates (an integer
    index), so the two line up directly only when their lengths agree; a
    single-node op maps its slots through its recorded inputs instead.
    """

    fire = recorder.fires.get(node_ptr(edge.node))
    if fire is None:
        return None
    grad_in = fire[1]
    width = len(next_nodes(edge.node))
    index = (
        edge.index
        if len(grad_in) == width
        else plan.input_slot.get((node_ptr(edge.node), edge.index))
    )
    if index is None or index >= len(grad_in):
        raise Unavailable(
            f"{node_name(edge.node)} reports {len(grad_in)} input slots to its post hook but has "
            f"{width} next functions, so its gradient slots cannot be matched"
        )
    return grad_in[index]


def _outgoing(state: _Retained, plan: _Plan, recorder: _Recorder, ptr: int) -> tuple[Any, ...]:
    """The op's outgoing gradient per labelled parent occurrence."""

    site = plan.op_nodes[ptr]
    list_slot = _has_list_slot(site, plan.nodes[ptr])
    values: list[Any] = []
    for leaf, edge in zip(site.capture.tensor_inputs, plan.aligned[ptr], strict=True):
        if leaf.label is None:
            continue
        if edge is None or edge.target is None:
            values.append(None)
        elif list_slot and node_ptr(edge.node) == ptr:
            if state.labelled_uses.get(leaf.label, 0) != 1:
                raise Unavailable(
                    f"Paddle's GradNodeBase._register_post_hook cannot return the list input of "
                    f"{site.slots[0]!r}, and {leaf.label!r} feeds other ops too, so the gradient "
                    "this op sends to it is not observable"
                )
            values.append(recorder.tensor_grads.get(leaf.label))
        else:
            values.append(_slot_value(plan, recorder, edge))
    return tuple(values)


def _discoveries(state: _Retained, plan: _Plan) -> list[GradFnDiscovered]:
    """Describe walked grad nodes with their recorded op, parameter and successor links."""

    events = []
    for ptr, node in plan.nodes.items():
        site = plan.op_nodes.get(ptr)
        leaf = plan.leaf_of.get(ptr)
        name = node_name(node)
        events.append(
            GradFnDiscovered(
                object_id=ptr,
                class_name=name,
                class_qualname=name,
                is_custom=name.startswith("GradNodePyLayer"),
                op_label=None if site is None else state.final_labels.get(site.slots[0]),
                param_ref=leaf[1] if leaf is not None and leaf[0] == "param" else None,
                created_in_pass=None,
                creator_object_id=None,
                source={},
                topology=tuple(node_ptr(item) for item in next_nodes(node) if item is not None),
            )
        )
    return events


def _fire(ptr: int, pass_index: int, stamp: float, outgoing: Any, incoming: Any) -> GradFnFired:
    """Build one native-node firing with outgoing input and incoming output gradients."""

    return GradFnFired(
        object_id=ptr,
        pass_index=pass_index,
        grad_input_refs=tuple(outgoing),
        grad_output_refs=tuple(incoming),
        fire_record=None,
        timestamp=stamp,
    )


def _op_fire(
    state: _Retained, plan: _Plan, recorder: _Recorder, ptr: int, pass_index: int
) -> GradFnFired | None:
    """Build an observed op firing from aligned outgoing slots and its output tensor hooks."""

    site = plan.op_nodes[ptr]
    incoming = tuple(recorder.tensor_grads.get(label) for label in site.slots)
    fire = recorder.fires.get(ptr)
    if fire is None:
        times = [
            recorder.tensor_times[label] for label in site.slots if label in recorder.tensor_times
        ]
        if not times:
            return None
        stamp = min(times)
    else:
        stamp = fire[0]
    return _fire(ptr, pass_index, stamp, _outgoing(state, plan, recorder, ptr), incoming)


def _leaf_fire(plan: _Plan, recorder: _Recorder, ptr: int, pass_index: int) -> GradFnFired | None:
    """Build an accumulation-node firing only when its input or parameter hook reported."""

    kind, key = plan.leaf_of[ptr]
    grads = recorder.tensor_grads if kind == "input" else recorder.param_grads
    times = recorder.tensor_times if kind == "input" else recorder.param_times
    if key not in grads:
        return None
    return _fire(ptr, pass_index, times[key], (), (grads[key],))


def _fires(
    state: _Retained, plan: _Plan, recorder: _Recorder, pass_index: int
) -> list[GradFnFired]:
    """One fire per node the pass observed executing."""

    fires: list[GradFnFired | None] = []
    for ptr in plan.nodes:
        if ptr in plan.op_nodes:
            fires.append(_op_fire(state, plan, recorder, ptr, pass_index))
        elif ptr in plan.leaf_of:
            fires.append(_leaf_fire(plan, recorder, ptr, pass_index))
        elif ptr in recorder.fires:
            stamp, grad_in, grad_out = recorder.fires[ptr]
            fires.append(_fire(ptr, pass_index, stamp, grad_in, grad_out))
    return [fire for fire in fires if fire is not None]


def _grad_events(state: _Retained, recorder: _Recorder, pass_index: int, stamp: float) -> list[Any]:
    """Build metadata and payload observations for recorded op and parameter gradients."""

    def meta(value: Any) -> dict[str, Any]:
        """Read a Paddle gradient's shape, dtype and storage byte count for an event."""

        return {
            "shape": tuple(int(dim) for dim in value.shape),
            "dtype": str(value.dtype),
            "memory": _nbytes(value),
        }

    ops = [
        OpGradObserved(
            op_label=label,
            pass_index=pass_index,
            payload_ref=value,
            transformed_payload_ref=None,
            timestamp=recorder.tensor_times.get(label, stamp),
            **meta(value),
        )
        for label, value in recorder.tensor_grads.items()
        if value is not None and label in state.final_labels
    ]
    params = [
        ParamGradObserved(
            param_address=address,
            pass_index=pass_index,
            payload_ref=value,
            timestamp=recorder.param_times.get(address, stamp),
            **meta(value),
        )
        for address, value in recorder.param_grads.items()
        if value is not None
    ]
    return [*ops, *params]


def _start(pass_index: int, stamp: float) -> BackwardPassStart:
    """Build an explicit Paddle pass-start event, leaving unobserved engine fields unset."""

    return BackwardPassStart(
        pass_index=pass_index,
        trigger="backward",
        implicit=False,
        outer_context=None,
        call_context_ref=None,
        root_meta=(),
        root_grad_arguments=None,
        inputs_subset=(),
        order=None,
        origin_backward_pass=None,
        save_grads_policy_repr=None,
        engine_flags=None,
        forward_op_count_at_trigger=None,
        timestamp=stamp,
    )


def _run(state: _Retained, plan: _Plan, loss: Any, retain_graph: bool) -> tuple[_Recorder, float]:
    """Run Paddle's backward with the hooks reporting; returns what they saw and its duration."""

    recorder = _Recorder()
    handles = []
    with _state.pause_logging():
        for address, param in state.params.items():
            if is_differentiable(param):
                handles.append(param.register_hook(state.scope._tensor_hook(address, "param")))
    state.scope.recorder = recorder
    started = time.monotonic()
    try:
        loss.backward(retain_graph=retain_graph)
    finally:
        state.scope.recorder = None
        for handle in handles:
            handle.remove()
    duration = time.monotonic() - started
    if recorder.errors:
        raise Unavailable(f"a grad-node hook failed: {recorder.errors[0]}")
    return recorder, duration


def _record(trace: Any, loss: Any, backward_kwargs: dict[str, Any]) -> tuple[list[Any], int]:
    """Run the pass and build its events; raises :class:`Unavailable` with the reason."""

    state = trace.__dict__.get(STATE_KEY)
    if state is None:
        raise Unavailable(
            "the capture kept no grad nodes; capture with "
            "capture=tl.options.CaptureOptions(backward_ready=True) first"
        )
    extra = sorted(set(backward_kwargs) - _BACKWARD_KWARGS)
    if extra:
        raise Unavailable(f"Paddle backward takes only retain_graph (got {extra})")
    tensor = _resolve_loss(state, loss)
    plan = _plan(state, tensor.grad_fn)
    stamp = time.time()
    recorder, duration = _run(state, plan, tensor, bool(backward_kwargs.get("retain_graph")))
    pass_index = next_backward_pass_index(trace)
    end = BackwardPassEnd(
        pass_index=pass_index,
        duration=duration,
        peak_memory=None,
        status="ok",
        order_attribution_coverage=None,
    )
    events = [
        _start(pass_index, stamp),
        *_discoveries(state, plan),
        *_fires(state, plan, recorder, pass_index),
        *_grad_events(state, recorder, pass_index, stamp),
        end,
    ]
    return events, node_ptr(tensor.grad_fn)


def record_backward(trace: Any, loss: Any = None, **backward_kwargs: Any) -> None:
    """Run one Paddle backward pass from ``loss`` and journal what it executed.

    Parameters
    ----------
    trace:
        A Paddle trace captured inside :func:`backward_ready_scope`.
    loss:
        A scalar Paddle tensor computed from the live output, a callable mapping
        the model's output to one, or ``None`` when the output is the scalar loss.
    **backward_kwargs:
        ``retain_graph`` only, with ``Tensor.backward``'s meaning.

    Raises
    ------
    RunCapabilityUnavailableError
        When the capture was not backward-ready, the loss is not connected, a
        needed Paddle binding is missing, or a gradient the record needs is not
        observable.
    """

    try:
        events, root = _record(trace, loss, backward_kwargs)
    except Unavailable as error:
        raise RunCapabilityUnavailableError(
            f"backward() is unavailable on this Paddle trace: {error}.",
            code=_CODE,
            detection_stage=_DETECTION_STAGE,
        ) from None
    for event in events:
        journal_backward_event(trace, event)
    set_pass_roots(trace, events[0].pass_index, [root])
