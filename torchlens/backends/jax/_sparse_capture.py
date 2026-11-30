"""Selective ``save=`` decided at JAX capture time: unselected values are never retained.

A static-label selector (``tl.label``, ``tl.func``, ``tl.label_contains`` and
their boolean composites) names ops by their final labels, which exist only
after the capture pipeline runs. A JAX capture whose ``save=`` is such a
selector can use two passes:

1. a structure pass keeps no equation values (each is freed after its last use)
   and yields the final labels; the selector is evaluated on its ops;
2. if any selected equation was released, a value pass retains the selected equations.

Both passes interpret the same closed jaxpr with the same concrete inputs, so
labels, edges and taken branches agree. The returned trace holds payloads for
the selected ops only. Unselected values live in a private spool for replay.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from ..._io._json import loads_bounded
from .._spill import _SpillStore
from ._retention import KEEP_NONE, is_released, keep_only, pending_retention

#: Options whose features read every equation value after capture; a capture
#: that sets one keeps the plain full capture and hides payloads afterwards.
_NEEDS_EVERY_VALUE = ("backward_ready", "save_grads", "grad_options", "intervene")


def sparse_save_passes(
    is_static: Callable[[Any], bool],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Return a decorator making a static-label ``save=`` capture retain only its ops.

    Parameters
    ----------
    is_static
        Whether a ``save=`` value is a selector of static-label kinds only (the
        test ``apply_static_label_save_policy`` uses to evaluate it on ops).

    Returns
    -------
    Callable
        Decorator for ``JAXBackend.capture_trace``: eligible selective captures
        run as a structure pass plus a value pass, every other capture runs
        unchanged.
    """

    return functools.partial(_wrap_capture, is_static=is_static)


def _wrap_capture(
    capture_trace: Callable[..., Any], *, is_static: Callable[[Any], bool]
) -> Callable[..., Any]:
    """Wrap one capture method (see :func:`sparse_save_passes`)."""

    accepted = frozenset(inspect.signature(capture_trace).parameters)

    @functools.wraps(capture_trace)
    def capture(
        self: Any, model: Any, input_args: Any, input_kwargs: Any = None, **options: Any
    ) -> Any:
        """Route eligible static selectors through the two-pass capture."""
        selector: Any = options.get("save")
        if not _eligible(selector, options, accepted, is_static):
            return capture_trace(self, model, input_args, input_kwargs, **options)
        witnesses = _SpillStore(_write_witness, _read_witness)
        try:
            with pending_retention(dataclasses.replace(KEEP_NONE, witnesses=witnesses)):
                structure = capture_trace(self, model, input_args, input_kwargs, **options)
            keep = selected_capture_indexes(structure, selector)
            if all(op.has_saved_activation for op in structure._layer_list if selector(op)):
                return _attach_witnesses(structure, witnesses)
            del structure
            witnesses.close()
            witnesses = _SpillStore(_write_witness, _read_witness)
            with pending_retention(dataclasses.replace(keep, witnesses=witnesses)):
                trace = capture_trace(self, model, input_args, input_kwargs, **options)
            return _attach_witnesses(trace, witnesses)
        except BaseException:
            witnesses.close()
            raise

    return capture


def _attach_witnesses(trace: Any, witnesses: _SpillStore) -> Any:
    """Expose released values to replay through their original equation labels."""
    by_index = trace._jax_capture_index_to_raw_op_label
    outputs = {
        by_index[c.index]: c.output_values
        for c in trace.jax_equation_captures
        if c.index in by_index and any(is_released(v) for v in c.output_values)
    }
    trace._selective_save_hidden_payloads = _WitnessOutputs(
        witnesses, outputs, trace._selective_save_hidden_payloads
    )
    return trace


def _eligible(
    selector: Any,
    options: Mapping[str, Any],
    accepted: frozenset[str],
    is_static: Callable[[Any], bool],
) -> bool:
    """Return whether a capture can decide retention from a structure pass."""

    return ineligible_reason(selector, options, accepted, is_static) is None


def ineligible_reason(
    selector: Any,
    options: Mapping[str, Any],
    accepted: frozenset[str],
    is_static: Callable[[Any], bool],
) -> str | None:
    """Return why a capture keeps the full capture, or ``None`` when it can run sparse.

    Parameters
    ----------
    selector
        The ``save=`` value.
    options
        Keyword options of the capture call.
    accepted
        Option names the capture method declares.
    is_static
        Whether ``selector`` is a static-label selector.

    Returns
    -------
    str | None
        A short reason, or ``None`` when the two-pass capture applies.
    """

    if selector is None or not is_static(selector):
        return "save= is not a static-label selector"
    unknown = sorted(n for n, v in options.items() if n not in accepted and _is_set(v))
    if unknown:
        return f"options outside the capture signature: {unknown}"
    if _is_set(options.get("lookback")):
        return "lookback keeps payloads of unselected predecessors"
    reader = _every_value_reader(options)
    return None if reader is None else f"{reader} reads every equation value"


def _every_value_reader(options: Mapping[str, Any]) -> str | None:
    """Return the first set option (flat or in ``capture=``) that reads every value."""

    grouped = options.get("capture")
    for name in _NEEDS_EVERY_VALUE:
        if _is_set(options.get(name)) or _is_set(getattr(grouped, name, None)):
            return name
    return None


def _is_set(value: Any) -> bool:
    """Return whether an option value asks for a feature (``MISSING``, ``None``, ``False``, ``0`` do not)."""

    if value is None or value is False or (type(value) is int and value == 0):
        return False
    return type(value).__name__ != "MissingType"


def selected_capture_indexes(structure: Any, selector: Any) -> Any:
    """Return the retention keeping the captures of the ops ``selector`` selects.

    Parameters
    ----------
    structure
        The structure pass's finished trace.
    selector
        The static-label ``save=`` selector.

    Returns
    -------
    Retention
        Capture indexes whose values the value pass keeps.
    """

    selected = {
        str(op._label_raw)
        for op in structure._layer_list
        if getattr(op, "_label_raw", None) is not None and bool(selector(op))
    }
    raw_by_index = getattr(structure, "_jax_capture_index_to_raw_op_label", {})
    return keep_only(index for index, raw in raw_by_index.items() if raw in selected)


def _write_witness(path: str, value: Any) -> None:
    """Write the array buffer directly, preserving extended dtypes such as bfloat16."""
    import json

    import jax
    import numpy as np

    key_impl = None
    if hasattr(value, "dtype") and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        key_impl = str(jax.random.key_impl(value))
        value = jax.random.key_data(value)
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("Object arrays cannot be stored as private replay witnesses")
    with open(path, "wb") as stream:
        stream.write((json.dumps([array.dtype.name, array.shape, key_impl]) + "\n").encode("ascii"))
        array.tofile(stream)


def _read_witness(path: str) -> Any:
    """Read a bounded dtype and shape header before loading the array."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    with open(path, "rb") as stream:
        header_limit = 64 * 1024
        header = stream.readline(header_limit + 1).decode("ascii")
        dtype_name, shape, key_impl = loads_bounded(header, max_bytes=header_limit)
        array = jnp.asarray(np.fromfile(stream, dtype=jnp.dtype(dtype_name)).reshape(shape))
    return array if key_impl is None else jax.random.wrap_key_data(array, impl=key_impl)


class _WitnessOutputs(Mapping[str, Any]):
    """Look up released equation outputs by raw label."""

    def __init__(
        self, store: _SpillStore, outputs: dict[str, tuple[Any, ...]], saved: Mapping[str, Any]
    ) -> None:
        self.store = store
        self.outputs = outputs
        self.saved = saved

    def restore(self, value: Any) -> Any:
        """Read a released placeholder's original value."""
        return self.store[str(id(value))] if is_released(value) else value

    def __getitem__(self, label: str) -> Any:
        if label not in self.outputs:
            return self.saved[label]
        values = tuple(self.restore(v) for v in self.outputs[label])
        return values[0] if len(values) == 1 else values

    def __iter__(self) -> Iterator[str]:
        return iter(dict.fromkeys((*self.outputs, *self.saved)))

    def __len__(self) -> int:
        return len(self.outputs.keys() | self.saved.keys())

    def __contains__(self, label: object) -> bool:
        return label in self.outputs or label in self.saved


def restore_capture_inputs(capture: Any, hidden: Mapping[str, Any]) -> Any:
    """Restore input witnesses for the multi-result slot identity check."""
    if isinstance(hidden, _WitnessOutputs):
        inputs = tuple(hidden.restore(value) for value in capture.input_values)
        return dataclasses.replace(capture, input_values=inputs)
    return capture
