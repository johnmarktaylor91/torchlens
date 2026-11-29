"""JAX backend capture tests."""

from __future__ import annotations

import dataclasses
import json
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchlens as tl
from torchlens._data_classes._compaction import _COMPACTED_TRACES
from torchlens._postprocess.graph_traversal import _remove_orphan_nodes
from torchlens._record_type import record_type
from torchlens._validation_status import (
    REGION_REPLAY_CLASS,
    REGION_REPLAY_CLASS_KEY,
    REGION_REPLAY_IMPORTER_PROVENANCE,
    REGION_REPLAY_PROVENANCE_KEY,
    ValidationStatus,
)
from torchlens.backends.jax.backend import (
    _control_parent_labels,
    _data_parent_arg_positions,
    _data_parent_labels,
)
from torchlens.errors import BackendUnsupportedError
from torchlens.intervention._types import EdgeUseRecord
from torchlens.validation._invariants import MetadataInvariantError

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
lax = pytest.importorskip("jax.lax")
random = pytest.importorskip("jax.random")


pytestmark = [pytest.mark.backend_jax, pytest.mark.rare]


def _mlp(params: dict[str, Any], x: Any) -> Any:
    """Return a tiny JAX MLP output.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input array.

    Returns
    -------
    Any
        Output array.
    """

    hidden = jnp.tanh(x @ params["w1"] + params["b1"])
    return hidden @ params["w2"]


def _scan_recurrent(_: None, x: Any) -> Any:
    """Return an output with repeated body ops from an unrolled scan.

    Parameters
    ----------
    _
        Unused parameter placeholder.
    x
        Input vector scanned over the leading axis.

    Returns
    -------
    Any
        Scalar output from the final carry and stacked scan outputs.
    """

    def body(carry: Any, value: Any) -> tuple[Any, Any]:
        """Return one scan body step.

        Parameters
        ----------
        carry
            Running scalar carry.
        value
            Current scanned scalar.

        Returns
        -------
        tuple[Any, Any]
            Updated carry and emitted scalar.
        """

        updated = carry + value
        return updated, updated * 2.0

    final, ys = lax.scan(body, jnp.asarray(0.0, dtype=x.dtype), x)
    return final + jnp.sum(ys)


def _relu_block(params: dict[str, Any], x: Any) -> Any:
    """Return an output that lowers through JAX's library ReLU wrapper.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input array.

    Returns
    -------
    Any
        Output array.
    """

    return jax.nn.relu(x @ params["w"])


def _attention_block(params: dict[str, Any], x: Any) -> Any:
    """Return a small single-head attention output.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input sequence.

    Returns
    -------
    Any
        Attention block output.
    """

    q = x @ params["wq"]
    k = x @ params["wk"]
    v = x @ params["wv"]
    scores = (q @ jnp.swapaxes(k, -1, -2)) / jnp.sqrt(jnp.asarray(q.shape[-1], dtype=x.dtype))
    weights = jax.nn.softmax(scores, axis=-1)
    return weights @ v


def _operator_heavy(_: None, x: Any) -> Any:
    """Return an operator-heavy expression.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Combined expression result.
    """

    return ((x + 2.0) * (x - 1.0)) / jnp.maximum(x, 1.0)


def _method_spellings(_: None, x: Any) -> Any:
    """Return a result using array method spellings.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Method-spelling result.
    """

    return x.reshape((2, 3)).transpose().sum(axis=0)


def _reductions(_: None, x: Any) -> Any:
    """Return reductions over an input array.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Reduction result.
    """

    return x.sum(axis=0) + x.mean(axis=1, keepdims=True)


def _broadcasting(_: None, x: Any) -> Any:
    """Return a broadcasting-heavy expression.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Broadcast result.
    """

    return x + jnp.arange(x.shape[-1], dtype=x.dtype)


def _slicing(_: None, x: Any) -> Any:
    """Return a dynamic-slice-style expression.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Sliced result.
    """

    return x[:, 1:] * 2.0


def _einsum(_: None, x: Any) -> Any:
    """Return an einsum-lowered matrix product.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Einsum result.
    """

    return jnp.einsum("ij,jk->ik", x, x.T)


def _dtype_cast(_: None, x: Any) -> Any:
    """Return a dtype-cast expression.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    x
        Input array.

    Returns
    -------
    Any
        Cast result.
    """

    return x.astype(jnp.float32) + 1.0


def _depthwise_conv(params: dict[str, Any], x: Any) -> Any:
    """Return a grouped convolution output.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input image batch.

    Returns
    -------
    Any
        Convolution result.
    """

    return lax.conv_general_dilated(
        x,
        params["kernel"],
        (1, 1),
        "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=2,
    )


def _pointwise_relu(params: dict[str, Any], x: Any) -> Any:
    """Return a pointwise convolution followed by library ReLU.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input image batch.

    Returns
    -------
    Any
        Activated convolution result.
    """

    y = lax.conv_general_dilated(
        x, params["kernel"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return jax.nn.relu(y)


def _dropout_like(_: None, key: Any, x: Any) -> Any:
    """Return explicit-key dropout-like output.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    key
        Explicit JAX random key.
    x
        Input array.

    Returns
    -------
    Any
        Dropout-like result.
    """

    keep = random.bernoulli(key, 0.75, x.shape)
    return jnp.where(keep, x / 0.75, 0.0)


def _randint_index(_: None, key: Any, x: Any) -> Any:
    """Return an explicit-key random index selection.

    Parameters
    ----------
    _
        Unused parameter tree placeholder.
    key
        Explicit JAX random key.
    x
        Input array.

    Returns
    -------
    Any
        Selected row.
    """

    index = random.randint(key, (), 0, x.shape[0])
    return x[index]


def _layer_norm(params: dict[str, Any], x: Any) -> Any:
    """Return a layer-normalization expression.

    Parameters
    ----------
    params
        Parameter pytree.
    x
        Input array.

    Returns
    -------
    Any
        Normalized result.
    """

    centered = x - x.mean(axis=-1, keepdims=True)
    variance = jnp.mean(centered * centered, axis=-1, keepdims=True)
    return centered * lax.rsqrt(variance + 1e-5) * params["scale"] + params["bias"]


def _one_hot_take(params: dict[str, Any], x: Any) -> Any:
    """Return one-hot matrix selection.

    Parameters
    ----------
    params
        Explicit pytree containing row indices.
    x
        Input matrix.

    Returns
    -------
    Any
        One-hot selected rows.
    """

    return jax.nn.one_hot(params["indices"], x.shape[-1]) @ x.T


def _params() -> dict[str, Any]:
    """Build a nested parameter pytree.

    Returns
    -------
    dict[str, Any]
        Parameter pytree.
    """

    return {
        "w1": jnp.ones((3, 4)),
        "b1": jnp.zeros((4,)),
        "w2": jnp.ones((4, 2)),
    }


def _nested_params() -> dict[str, Any]:
    """Build a nested parameter pytree.

    Returns
    -------
    dict[str, Any]
        Nested parameter pytree.
    """

    return {
        "encoder": {"w": jnp.ones((3, 4)), "b": jnp.zeros((4,))},
        "head": {"w": jnp.ones((4, 2))},
    }


def _attention_params() -> dict[str, Any]:
    """Build parameter leaves for the attention corpus case.

    Returns
    -------
    dict[str, Any]
        Attention parameter pytree.
    """

    return {
        "wq": jnp.eye(4, dtype=jnp.float32),
        "wk": jnp.eye(4, dtype=jnp.float32),
        "wv": jnp.eye(4, dtype=jnp.float32),
    }


def _path_token(component: object) -> tuple[str, object]:
    """Return a comparable token for a TorchLens output-path component.

    Parameters
    ----------
    component
        Output-path component.

    Returns
    -------
    tuple[str, object]
        Component type name and stored key/index value.
    """

    if dataclasses.is_dataclass(component) and not isinstance(component, type):
        # Path components are single-field dataclasses (v11 keeps DictKey._key and
        # NamedField._name private), so read the one stored field by its declared name.
        (stored,) = dataclasses.fields(component)
        return (type(component).__name__, getattr(component, stored.name))
    return (type(component).__name__, component)


def _path_tokens(path: tuple[object, ...]) -> tuple[tuple[str, object], ...]:
    """Return comparable tokens for a TorchLens output path.

    Parameters
    ----------
    path
        Output container path.

    Returns
    -------
    tuple[tuple[str, object], ...]
        Comparable path tokens.
    """

    return tuple(_path_token(component) for component in path)


_CAPTURE_OPTIONS_FIELD_NAMES = frozenset(tl.options.CaptureOptions().as_dict())


def _trace_jax(model: Callable[..., Any], args: tuple[Any, ...], **kwargs: Any) -> Any:
    """Trace a JAX callable through the public API.

    Parameters
    ----------
    model
        JAX callable under test.
    args
        Public positional input tuple.
    **kwargs
        Additional public trace keyword arguments. Any name that is a
        ``CaptureOptions`` field (``jax_control_flow``,
        ``jax_max_control_flow_unroll``, ...) is routed through
        ``capture=CaptureOptions(...)`` -- the sprint removed every such flat
        kwarg from ``trace()``'s own signature, so passing one directly lands
        in ``**forward_kwargs`` and raises an unrelated "keyword(s) it does
        not route" error instead of exercising the backend option it names.

    Returns
    -------
    Any
        Captured JAX trace.
    """

    capture_kwargs = {
        name: kwargs.pop(name) for name in list(kwargs) if name in _CAPTURE_OPTIONS_FIELD_NAMES
    }
    if capture_kwargs:
        assert "capture" not in kwargs, "combine capture= and flat capture kwargs by hand"
        kwargs["capture"] = tl.options.CaptureOptions(**capture_kwargs)
    return tl.trace(cast(Any, model), args, backend="jax", **kwargs)


def _jax_equation_op(trace: Any, primitive: str) -> Any:
    """Return the first JAX equation op with a matching primitive name.

    Parameters
    ----------
    trace
        Captured JAX trace.
    primitive
        JAX primitive name to find.

    Returns
    -------
    Any
        Matching TorchLens op.
    """

    for op in trace._layer_list:
        if op.func_name == primitive and "jax_source_path" in op.annotations:
            return op
    raise AssertionError(f"missing JAX primitive op: {primitive}")


def _jax_region_ops(trace: Any, primitive: str | None = None) -> list[Any]:
    """Return JAX region boundary/projection ops from a trace.

    Parameters
    ----------
    trace
        Captured JAX trace.
    primitive
        Optional JAX primitive name to filter by.

    Returns
    -------
    list[Any]
        Region ops in trace order.
    """

    return [
        op
        for op in trace._layer_list
        if op.annotations.get("jax_capture_kind") in {"region", "region_output"}
        and (primitive is None or op.annotations.get("jax_region_primitive") == primitive)
    ]


def _fake_raw_node(
    label: str,
    *,
    parents: list[str] | None = None,
    children: list[str] | None = None,
    is_output: bool = False,
) -> SimpleNamespace:
    """Build a minimal raw graph node for postprocess pruning tests.

    Parameters
    ----------
    label
        Raw node label.
    parents
        Parent labels.
    children
        Child labels.
    is_output
        Whether the node is an output node.

    Returns
    -------
    SimpleNamespace
        Node carrying the fields used by ``_remove_orphan_nodes``.
    """

    return SimpleNamespace(
        _label_raw=label,
        label=label,
        parents=[] if parents is None else parents,
        children=[] if children is None else children,
        is_output=is_output,
        is_orphan=False,
        has_saved_activation=False,
        out_ref=None,
        out=None,
        func_call_id=None,
    )


def test_jax_trace_captures_equation_ops_and_params() -> None:
    """JAX raw functions should produce equation-backed TorchLens traces."""

    params = _params()
    x = jnp.ones((2, 3))

    trace = _trace_jax(_mlp, (params, x))

    assert trace.provenance.backend == "jax"
    assert trace.options.module_identity_mode == "function_root"
    assert trace.provenance.param_source == "pytree-derived"
    assert trace.modules["self"].address == "self"
    assert set(trace.params.keys()) == {"w1", "b1", "w2"}
    assert trace.params["w1"].backend_address == "pytree:w1"
    assert trace.params["w1"].resolver_status == "metadata_only"
    primitive_names = [op.func_name for op in trace._layer_list]
    assert "dot_general" in primitive_names
    assert "tanh" in primitive_names
    assert all(op.has_saved_activation for op in trace._layer_list)
    assert trace in _COMPACTED_TRACES
    assert trace.validate_forward_pass([])


def test_jax_function_root_attributes_params_to_consuming_ops() -> None:
    """``function_root`` mode must attribute params to the ops that use them.

    Regression test: ``jax_container_path`` is only set on the input-SOURCE
    event where a param first enters the trace (``_emit_arg_sources`` in
    ``torchlens/backends/jax/backend.py``) -- it is never set on the
    downstream ops that actually consume the param in a computation. The
    param-attach loop in ``_finish_trace`` previously matched directly on
    that annotation, so ``uses_params``/``used_by_ops``/``used_by_layers``
    all pointed at the input-echo ``input`` op instead of the real
    ``dot_general``/``broadcast_in_dim`` consumer, and
    ``trace._num_layers_with_params`` stayed 0 (confirmed by reverting the
    fix and re-running this exact scenario). Now params are attached to the
    op whose graph ``parents`` include the param's source label -- i.e. the
    op that actually took the param value as a computational operand.
    """

    params = _params()
    x = jnp.ones((2, 3))

    trace = _trace_jax(_mlp, (params, x))

    assert trace.options.module_identity_mode == "function_root"
    # 3 distinct layers genuinely use a param: the two matmuls (w1, w2) and
    # the bias broadcast (b1).
    assert trace._num_layers_with_params == 3

    param_using_ops = {op.label: op for op in trace._layer_list if op.has_params}
    assert param_using_ops
    # No bare input-echo op should be reported as "using" a param -- params
    # are consumed downstream, not at the point they enter the trace.
    for op in param_using_ops.values():
        assert op.func_name != "input"
        assert op.func_name in {"dot_general", "broadcast_in_dim"}

    used_addresses = {param.address for op in param_using_ops.values() for param in op._param_logs}
    assert used_addresses == {"w1", "b1", "w2"}

    for address in ("w1", "b1", "w2"):
        param = trace.params[address]
        assert param.used_by_ops, f"{address} should record at least one consuming op"
        assert param.used_by_layers, f"{address} should record at least one consuming layer"
        for op_label in param.used_by_ops:
            assert trace[op_label].func_name != "input"


def test_jax_trace_preserves_nested_param_paths() -> None:
    """Nested pytree parameter leaves should be addressable without raising."""

    def nested_mlp(params: dict[str, Any], x: Any) -> Any:
        """Return an MLP result from nested parameters."""

        hidden = jnp.tanh(x @ params["encoder"]["w"] + params["encoder"]["b"])
        return hidden @ params["head"]["w"]

    trace = _trace_jax(nested_mlp, (_nested_params(), jnp.ones((2, 3))))

    assert set(trace.params.keys()) == {"encoder.w", "encoder.b", "head.w"}
    assert trace.params["encoder.w"].backend_address == "pytree:encoder.w"
    assert trace.provenance.param_source == "pytree-derived"


def test_jax_trace_preserves_output_pytree_paths() -> None:
    """Structured JAX outputs should preserve output container paths."""

    def multi_output(params: dict[str, Any], x: Any) -> dict[str, Any]:
        """Return a nested output pytree."""

        hidden = jnp.tanh(x @ params["w1"] + params["b1"])
        logits = hidden @ params["w2"]
        return {"logits": logits, "hidden": (hidden, hidden + 1)}

    trace = _trace_jax(multi_output, (_params(), jnp.ones((2, 3))))
    outputs = [trace[label] for label in trace.output_layers]
    output_paths = {_path_tokens(tuple(output.container_path)) for output in outputs}

    assert len(outputs) == 3
    assert {output.multi_output_index for output in outputs} == {0, 1, 2}
    assert all(output.in_multi_output for output in outputs)
    assert output_paths == {
        (("DictKey", "hidden"), ("TupleIndex", 0)),
        (("DictKey", "hidden"), ("TupleIndex", 1)),
        (("DictKey", "logits"),),
    }
    assert trace.validate_forward_pass([])


def test_jax_trace_accepts_declared_static_argnums() -> None:
    """Declared static positional args should be excluded from dynamic jaxpr inputs."""

    def scaled(params: dict[str, Any], x: Any, scale: int) -> Any:
        """Return a statically scaled JAX result."""

        return (x @ params["w1"]) * scale

    trace = _trace_jax(
        scaled,
        (_params(), jnp.ones((2, 3)), 3),
        jax_static_argnums=2,
    )

    assert trace.options.jax_static_argnums == (2,)
    assert "mul" in {op.func_name for op in trace._layer_list}
    assert trace.validate_forward_pass([])


def test_jax_trace_inlines_allowlisted_pure_library_calls() -> None:
    """JAX library pure-call wrappers should inline into primitive equation ops."""

    params = {"w": jnp.ones((3, 3))}
    x = jnp.ones((2, 3))

    trace = _trace_jax(_relu_block, (params, x))

    assert "custom_jvp_call" in trace.provenance.jax_inlined_call_primitives
    assert any(capture.inlined for capture in trace.jax_equation_captures)
    assert "max" in {op.func_name for op in trace._layer_list}
    assert trace.validate_forward_pass([])


def test_jax_trace_inlines_non_allowlisted_jit_call() -> None:
    """Pure user ``jax.jit`` calls should inline without relying on a name allowlist."""

    @jax.jit
    def user_dense(params: dict[str, Any], x: Any) -> Any:
        """Return a dense block behind a non-allowlisted JIT boundary."""

        return (x @ params["w1"]) + params["b1"]

    def model(params: dict[str, Any], x: Any) -> Any:
        """Return output through the nested JIT block."""

        return user_dense(params, x) * 2.0

    trace = _trace_jax(model, (_params(), jnp.ones((2, 3), dtype=jnp.float32)))
    inlined_ops = [op for op in trace._layer_list if op.annotations.get("jax_inlined") is True]

    assert "jit" in trace.provenance.jax_inlined_call_primitives
    assert "dot_general" in {op.func_name for op in inlined_ops}
    assert "add" in {op.func_name for op in inlined_ops}
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_inlines_jitted_scan_and_unrolls_body() -> None:
    """A pure JIT-wrapped scan should inline, then use the existing scan unroll path."""

    @jax.jit
    def user_scan(carry0: Any, xs: Any) -> Any:
        """Return a scan output behind a non-allowlisted JIT boundary."""

        def body(carry: Any, item: Any) -> tuple[Any, Any]:
            """Return one additive scan step."""

            carry_next = carry + item
            return carry_next, carry_next

        return lax.scan(body, carry0, xs)[1]

    def model(params: dict[str, Any], xs: Any) -> Any:
        """Return output through the nested JIT-wrapped scan."""

        return user_scan(params["carry0"], xs)

    trace = _trace_jax(
        model,
        ({"carry0": jnp.asarray(0.0, dtype=jnp.float32)}, jnp.arange(4, dtype=jnp.float32)),
    )
    body_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add"
        and op.annotations.get("jax_inlined") is True
        and ":jit/" in op.annotations.get("jax_source_path", "")
        and "/body/" in op.annotations.get("jax_source_path", "")
    ]

    assert "jit" in trace.provenance.jax_inlined_call_primitives
    assert len(body_adds) == 4
    assert any(op.annotations.get("jax_capture_kind") == "scan_stack" for op in trace._layer_list)
    assert trace.validate_forward_pass([]) is True


def test_jax_repeated_op_block_groups_into_passes() -> None:
    """Repeated equivalent JAX op blocks should share multi-pass layer groups."""

    def repeated_block(_: None, x: Any) -> Any:
        """Return two structurally identical add/mul blocks."""

        y = x + 1.0
        y = y * 2.0
        y = y + 1.0
        return y * 2.0

    trace = _trace_jax(
        repeated_block,
        (None, jnp.ones((2, 3), dtype=jnp.float32)),
    )
    add_ops = [op for op in trace._layer_list if op.func_name == "add"]
    mul_ops = [op for op in trace._layer_list if op.func_name == "mul"]

    assert [op.pass_number for op in add_ops] == [1, 2]
    assert [op.pass_number for op in mul_ops] == [1, 2]
    assert {op.layer_label for op in add_ops} == {add_ops[0].layer_label}
    assert {op.layer_label for op in mul_ops} == {mul_ops[0].layer_label}
    assert all(op.num_passes == 2 for op in (*add_ops, *mul_ops))
    assert add_ops[0].graph.recurrent_ops == tuple(op.label for op in add_ops)
    assert mul_ops[0].graph.recurrent_ops == tuple(op.label for op in mul_ops)
    assert trace._layer_num_calls[add_ops[0].layer_label] == 2
    assert trace._layer_num_calls[mul_ops[0].layer_label] == 2
    assert trace.validate_forward_pass([])


def test_jax_validate_public_entry_returns_real_bool() -> None:
    """Public validation should capture and validate JAX traces."""

    assert tl.validate(
        cast(Any, _mlp),
        (_params(), jnp.ones((2, 3))),
        scope="forward",
        backend="jax",
    )


def test_jax_validation_fails_when_equation_output_is_corrupted() -> None:
    """Replay validation should catch a corrupted saved equation output."""

    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))))
    tanh_op = _jax_equation_op(trace, "tanh")

    tanh_op._internal_set("out", tanh_op.out + jnp.asarray(0.5, dtype=tanh_op.out.dtype))

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert trace.validation_replay_status.state == "failed"
    assert trace.validation_replay_status.state != "unverified"


def test_jax_validation_fails_when_parent_edge_is_rewired_wrong() -> None:
    """Replay validation should catch graph parent wiring that points to the wrong payload."""

    def add_then_square(_: None, x: Any, y: Any) -> Any:
        """Return a result with same-shaped parent inputs."""

        summed = x + y
        return summed * summed

    trace = _trace_jax(
        add_then_square,
        (
            None,
            jnp.ones((2, 3), dtype=jnp.float32),
            jnp.full((2, 3), 3.0, dtype=jnp.float32),
        ),
    )
    add_op = _jax_equation_op(trace, "add")
    wrong_parent = add_op.call.parent_arg_positions["args"][0]

    add_op.call.parent_arg_positions["args"][1] = wrong_parent
    add_op.parents = [wrong_parent]

    assert trace.validate_forward_pass([], validate_metadata=False) is False


def test_jax_synthetic_control_parent_is_not_a_value_replay_parent() -> None:
    """Synthetic control edges should be topology-only for JAX validation."""

    def add_then_square(_: None, x: Any, y: Any) -> Any:
        """Return a square with an injectable control-parent fixture.

        Parameters
        ----------
        _
            Unused params placeholder.
        x
            First input array.
        y
            Second input array.

        Returns
        -------
        Any
            Squared sum.
        """

        summed = x + y
        return summed * summed

    trace = _trace_jax(
        add_then_square,
        (
            None,
            jnp.ones((2, 3), dtype=jnp.float32),
            jnp.full((2, 3), 3.0, dtype=jnp.float32),
        ),
    )
    add_op = _jax_equation_op(trace, "add")
    mul_op = _jax_equation_op(trace, "mul")
    control_parent = next(op for op in trace._layer_list if op.is_input)

    mul_op.parents = tuple(mul_op.parents) + (control_parent._label_raw,)
    control_parent.children = tuple(control_parent.children) + (mul_op._label_raw,)
    mul_op._internal_set(
        "_edge_uses",
        [
            *mul_op._edge_uses,
            EdgeUseRecord(
                parent_label=control_parent._label_raw,
                child_label=mul_op._label_raw,
                arg_kind="positional",
                arg_path=(),
                view_or_copy="unknown",
                parent_func_call_id=control_parent.call.call_id,
                child_func_call_id=cast(int, mul_op.call.call_id),
                edge_use="control",
            ),
        ],
    )

    assert control_parent._label_raw in _control_parent_labels(mul_op)
    assert control_parent._label_raw not in _data_parent_labels(mul_op)
    # Torch parity: parent_arg_positions resolves through the CONDITIONAL
    # label map (bare layer_label for a single-pass referenced op, like this
    # add; pass-qualified only for a multi-pass one), matching parents/
    # children and `postprocess/labeling.py`'s own arg-location rename.
    assert _data_parent_arg_positions(mul_op) == {0: add_op.layer_label, 1: add_op.layer_label}
    assert trace.validate_forward_pass([], validate_metadata=False)


def test_synthetic_control_parent_is_retained_by_orphan_pruning() -> None:
    """Orphan pruning should traverse control parents as topology edges."""

    class FakeTrace:
        """Minimal raw graph holder for the pruning contract."""

        def __init__(self) -> None:
            """Initialize a tiny graph with one control-only parent.

            Returns
            -------
            None
                The raw graph fields are populated in place.
            """

            from torchlens._ir.workspaces import (
                ModuleCaptureWorkspace,
                RawGraphWorkspace,
                WrapperRuntimeWorkspace,
            )

            self._raw_graph_ws = RawGraphWorkspace()
            self._module_capture_ws = ModuleCaptureWorkspace()
            self._wrapper_runtime_ws = WrapperRuntimeWorkspace()
            decision = _fake_raw_node("decision")
            child = _fake_raw_node("child", parents=["decision"], children=["output"])
            output = _fake_raw_node("output", parents=["child"], is_output=True)
            orphan = _fake_raw_node("orphan")
            decision.children.append("child")
            self._raw_graph_ws.raw_layer_labels_list = ["decision", "child", "output", "orphan"]
            self._raw_graph_ws.raw_layer_dict = OrderedDict(
                (node._label_raw, node) for node in (decision, child, output, orphan)
            )
            self.input_layers: list[str] = []
            self.output_layers = ["output"]
            self.buffer_layers: list[str] = []
            self.internal_sink_ops: list[str] = []
            self.internally_terminated_bool_ops: list[str] = []
            self._options_keep_orphans = False
            self.is_stopped = False
            self._orphan_labels: list[str] = []

        def _batch_remove_log_entries(
            self, _orphan_entries: list[SimpleNamespace], *, remove_references: bool
        ) -> None:
            """Accept the postprocess pruning callback.

            Parameters
            ----------
            _orphan_entries
                Orphan entries selected for removal.
            remove_references
                Whether references should be scrubbed.

            Returns
            -------
            None
                This fixture does not need reference scrubbing.
            """

            return None

    fake_trace = FakeTrace()

    _remove_orphan_nodes(fake_trace)  # type: ignore[arg-type]

    assert fake_trace._raw_graph_ws.raw_layer_labels_list == ["decision", "child", "output"]
    assert fake_trace._orphan_labels == ["orphan"]


def test_jax_validation_fails_when_saved_payload_is_dropped() -> None:
    """Replay validation should catch a dropped JAX equation payload."""

    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))))
    tanh_op = _jax_equation_op(trace, "tanh")

    tanh_op._internal_set("has_saved_activation", False)

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert trace.validation_replay_status.state == "failed"
    assert trace.validation_replay_status.state != "unverified"


def test_jax_validation_reports_synthetic_importer_region_as_unverified() -> None:
    """Successful replay plus importer-owned synthetic regions folds to unverified."""

    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))))
    region_op = SimpleNamespace(layer_label="synthetic_region", annotations={})
    trace._layer_list.append(region_op)
    trace.annotations[REGION_REPLAY_PROVENANCE_KEY] = REGION_REPLAY_IMPORTER_PROVENANCE
    region_op.annotations[REGION_REPLAY_CLASS_KEY] = REGION_REPLAY_CLASS
    region_op.annotations[REGION_REPLAY_PROVENANCE_KEY] = REGION_REPLAY_IMPORTER_PROVENANCE

    result = trace.validate_forward_pass([], validate_metadata=False)

    assert isinstance(result, ValidationStatus)
    assert result.state == "unverified"
    assert result.is_available is True
    assert result.num_replayed_ops > 0
    assert result.num_unverified_ops == 1
    with pytest.raises(TypeError, match="not a boolean"):
        bool(result)


def test_jax_scan_over_cap_imports_unverified_region() -> None:
    """Over-cap ``lax.scan`` should fall back to a region with projection outputs."""

    def uses_scan(params: dict[str, Any], x: Any) -> Any:
        """Return a scan output whose static length exceeds the unroll cap."""

        del params
        return lax.scan(lambda carry, item: (carry + item, carry), x[0], x)[1]

    trace = _trace_jax(
        uses_scan,
        ({}, jnp.ones((5,), dtype=jnp.float32)),
        jax_max_control_flow_unroll=2,
    )
    region_ops = _jax_region_ops(trace, "scan")
    boundary_ops = [op for op in region_ops if op.annotations.get("jax_capture_kind") == "region"]
    projection_ops = [
        op for op in region_ops if op.annotations.get("jax_capture_kind") == "region_output"
    ]

    assert len(boundary_ops) == 1
    assert len(projection_ops) == 2
    assert boundary_ops[0].annotations[REGION_REPLAY_CLASS_KEY] == REGION_REPLAY_CLASS
    assert boundary_ops[0].annotations["jax_region_reason"] == "scan_length_exceeds_unroll_cap"
    assert trace.validate_forward_pass([]).state == "unverified"
    assert trace.validation_replay_status.num_unverified_ops == 1


def test_jax_dynamic_while_over_cap_imports_unverified_region() -> None:
    """Over-cap ``lax.while_loop`` should roll back partial unroll and emit a region."""

    def uses_while(params: dict[str, Any], x: Any) -> Any:
        """Return a while-loop output that exceeds the unroll cap."""

        del params
        return lax.while_loop(
            lambda state: state[0] < 5,
            lambda state: (state[0] + 1, state[1] + 1.0),
            (0, x),
        )[1]

    trace = _trace_jax(
        uses_while,
        ({}, jnp.ones((2,), dtype=jnp.float32)),
        jax_max_control_flow_unroll=2,
    )
    region_ops = _jax_region_ops(trace, "while")
    replay_kinds = {
        op.annotations.get("jax_capture_kind")
        for op in trace._layer_list
        if "jax_capture_kind" in op.annotations
    }

    assert len([op for op in region_ops if record_type(op) == "jax_region"]) == 1
    assert len([op for op in region_ops if record_type(op) == "jax_region_out"]) == 2
    assert "while_decision" not in replay_kinds
    assert trace.validate_forward_pass([]).state == "unverified"


def test_jax_custom_vjp_forward_imports_unverified_region() -> None:
    """Forward ``custom_vjp_call`` should import as an unverified region."""

    @jax.custom_vjp
    def custom_square(x: Any) -> Any:
        """Return a custom-VJP square."""

        return x * x

    def fwd(x: Any) -> tuple[Any, Any]:
        """Return custom VJP forward output and residual."""

        return custom_square(x), x

    def bwd(residual: Any, grad: Any) -> tuple[Any]:
        """Return custom VJP backward output."""

        return (2 * residual * grad,)

    custom_square.defvjp(fwd, bwd)

    def uses_custom_vjp(params: dict[str, Any], x: Any) -> Any:
        """Return output through a custom-VJP function."""

        del params
        return custom_square(x) + 1.0

    trace = _trace_jax(
        uses_custom_vjp,
        ({}, jnp.ones((2, 3), dtype=jnp.float32)),
    )
    region_ops = _jax_region_ops(trace, "custom_vjp_call")

    assert len([op for op in region_ops if record_type(op) == "jax_region"]) == 1
    assert len([op for op in region_ops if record_type(op) == "jax_region_out"]) == 1
    assert trace.validate_forward_pass([]).state == "unverified"


def test_jax_region_boundary_corruption_is_caught() -> None:
    """Region seam validation should catch corrupted boundary payloads."""

    def uses_scan(params: dict[str, Any], x: Any) -> Any:
        """Return an over-cap scan output."""

        del params
        return lax.scan(lambda carry, item: (carry + item, carry), x[0], x)[1]

    trace = _trace_jax(
        uses_scan,
        ({}, jnp.ones((5,), dtype=jnp.float32)),
        jax_max_control_flow_unroll=2,
    )
    boundary = next(op for op in _jax_region_ops(trace, "scan") if op.type == "jax_region")
    corrupted = (boundary.out[0] + 10.0, *boundary.out[1:])
    boundary._internal_set("out", corrupted)

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert trace.validation_replay_status.state == "failed"


def test_jax_region_does_not_mask_downstream_replay_failure() -> None:
    """A replayable child failure should dominate region unverified status."""

    @jax.custom_vjp
    def custom_square(x: Any) -> Any:
        """Return a custom-VJP square."""

        return x * x

    def fwd(x: Any) -> tuple[Any, Any]:
        """Return custom VJP forward output and residual."""

        return custom_square(x), x

    def bwd(residual: Any, grad: Any) -> tuple[Any]:
        """Return custom VJP backward output."""

        return (2 * residual * grad,)

    custom_square.defvjp(fwd, bwd)

    def uses_custom_vjp(params: dict[str, Any], x: Any) -> Any:
        """Return a replayable add after a custom-VJP region."""

        del params
        return custom_square(x) + 1.0

    trace = _trace_jax(
        uses_custom_vjp,
        ({}, jnp.ones((2, 3), dtype=jnp.float32)),
    )
    add_op = _jax_equation_op(trace, "add")
    add_op._internal_set("out", add_op.out + 10.0)

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert trace.validation_replay_status.state == "failed"


def test_jax_region_without_trace_importer_provenance_fails_invariants() -> None:
    """Region annotations require importer provenance on both trace and boundary."""

    def uses_scan(params: dict[str, Any], x: Any) -> Any:
        """Return an over-cap scan output."""

        del params
        return lax.scan(lambda carry, item: (carry + item, carry), x[0], x)[1]

    trace = _trace_jax(
        uses_scan,
        ({}, jnp.ones((5,), dtype=jnp.float32)),
        jax_max_control_flow_unroll=2,
    )
    trace.annotations.pop(REGION_REPLAY_PROVENANCE_KEY, None)

    with pytest.raises(MetadataInvariantError, match="region_replay_provenance"):
        trace.check_metadata_invariants()


def test_jax_region_summary_pandas_and_draw_work(tmp_path: Path) -> None:
    """Region traces should work with summary, pandas export, and graph drawing."""

    def uses_scan(params: dict[str, Any], x: Any) -> Any:
        """Return an over-cap scan output."""

        del params
        return lax.scan(lambda carry, item: (carry + item, carry), x[0], x)[1]

    trace = _trace_jax(
        uses_scan,
        ({}, jnp.ones((5,), dtype=jnp.float32)),
        jax_max_control_flow_unroll=2,
    )

    assert "jax_region" in trace.summary(level="op")
    assert len(trace.to_pandas()) == len(trace._layer_list)
    dot = trace.draw(
        path=str(tmp_path / "jax_region_graph"),
        file_format="dot",
    ).dot
    assert "jax_region" in dot


# Measured 8.0 s wall / 8.6 s CPU on the GitHub jax preview leg (2026-10-03).
@pytest.mark.heavy
def test_jax_trace_accepts_s0j_extended_corpus_subset() -> None:
    """Representative S0.J corpus cases should capture through public JAX tracing."""

    cases: tuple[tuple[str, Callable[..., Any], tuple[Any, ...], set[str]], ...] = (
        (
            "attention",
            _attention_block,
            (_attention_params(), jnp.ones((2, 3, 4), dtype=jnp.float32)),
            {"dot_general", "div"},
        ),
        (
            "operator_heavy",
            _operator_heavy,
            (None, jnp.linspace(1.0, 3.0, 6, dtype=jnp.float32).reshape(2, 3)),
            {"add", "mul", "div", "max"},
        ),
        (
            "method_spellings",
            _method_spellings,
            (None, jnp.arange(6, dtype=jnp.float32)),
            {"reshape", "transpose", "reduce_sum"},
        ),
        (
            "reductions",
            _reductions,
            (None, jnp.arange(6, dtype=jnp.float32).reshape(2, 3)),
            {"reduce_sum", "div"},
        ),
        (
            "broadcasting",
            _broadcasting,
            (None, jnp.ones((2, 3), dtype=jnp.float32)),
            {"add"},
        ),
        (
            "slicing",
            _slicing,
            (None, jnp.arange(8, dtype=jnp.float32).reshape(2, 4)),
            {"slice", "mul"},
        ),
        (
            "einsum",
            _einsum,
            (None, jnp.arange(6, dtype=jnp.float32).reshape(2, 3)),
            {"dot_general"},
        ),
        (
            "dtype_cast",
            _dtype_cast,
            (None, jnp.arange(4, dtype=jnp.int32)),
            {"convert_element_type", "add"},
        ),
        (
            "depthwise_conv",
            _depthwise_conv,
            (
                {"kernel": jnp.ones((3, 3, 1, 2), dtype=jnp.float32) / 9.0},
                jnp.ones((1, 4, 4, 2), dtype=jnp.float32),
            ),
            {"conv_general_dilated"},
        ),
        (
            "pointwise_conv_relu",
            _pointwise_relu,
            (
                {"kernel": jnp.ones((1, 1, 2, 3), dtype=jnp.float32) / 2.0},
                jnp.ones((1, 4, 4, 2), dtype=jnp.float32),
            ),
            {"conv_general_dilated", "max"},
        ),
        (
            "dropout_like_explicit_key",
            _dropout_like,
            (None, random.key(42), jnp.ones((2, 3), dtype=jnp.float32)),
            {"random_bits", "lt", "select_n"},
        ),
        (
            "randint_index_explicit_key",
            _randint_index,
            (
                None,
                random.PRNGKey(7),
                jnp.arange(12, dtype=jnp.float32).reshape(4, 3),
            ),
            {"random_bits", "dynamic_slice"},
        ),
        (
            "layer_norm",
            _layer_norm,
            (
                {"scale": jnp.ones((4,), dtype=jnp.float32), "bias": jnp.zeros((4,))},
                jnp.arange(8, dtype=jnp.float32).reshape(2, 4),
            ),
            {"reduce_sum", "rsqrt"},
        ),
        (
            "one_hot_take",
            _one_hot_take,
            ({"indices": jnp.asarray([0, 2, 1], dtype=jnp.int32)}, jnp.eye(4, dtype=jnp.float32)),
            {"broadcast_in_dim", "eq", "dot_general"},
        ),
    )

    for name, fn, args, expected_primitives in cases:
        trace = _trace_jax(fn, args)
        primitive_names = {op.func_name for op in trace._layer_list}

        assert expected_primitives <= primitive_names, name
        assert trace.validate_forward_pass([]), name


def test_jax_trace_rejects_save_shaping_kwargs() -> None:
    """JAX preview should reject selective-save shaping."""

    with pytest.raises(BackendUnsupportedError, match="full-save only"):
        _trace_jax(_mlp, (_params(), jnp.ones((2, 3))), save=["tanh"])


def test_jax_static_label_save_filters_public_payloads(tmp_path: Path) -> None:
    """JAX static-label save should filter public payloads after full capture."""

    trace = _trace_jax(
        _mlp,
        (_params(), jnp.ones((2, 3))),
        save=tl.func("dot_general"),
    )
    saved_ops = list(trace.saved_ops)
    unsaved_ops = [op for op in trace._layer_list if not op.has_saved_activation]

    assert saved_ops
    assert {op.func_name for op in saved_ops} == {"dot_general"}
    assert unsaved_ops
    assert all(op.out is None and op._out_ref is None for op in unsaved_ops)
    assert all(op.shape is not None and op.dtype_ref is not None for op in unsaved_ops)
    assert len(trace.saved_ops) == len(saved_ops)
    assert int(trace.cost.saved_activation_memory) == sum(
        int(op.cost.activation_memory or 0) for op in saved_ops
    )
    assert trace.validate_forward_pass([]) is True

    path = tmp_path / "jax_selective_save.tlspec"
    trace.save(path, level="portable")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    out_entries = [entry for entry in manifest["body_index"] if entry.get("intended_use") == "out"]
    loaded = tl.load(path)

    assert len(out_entries) == len(trace.saved_ops)
    assert loaded.provenance.backend == "jax"
    assert len(list(loaded.saved_ops)) == len(trace.saved_ops)
    assert [op.has_saved_activation for op in loaded._layer_list] == [
        op.has_saved_activation for op in trace._layer_list
    ]
    assert loaded.validation_replay_status.reason == "loaded_trace_runtime_capture_stripped"


def test_jax_nested_param_pytree_saves_and_loads(tmp_path: Path) -> None:
    """Function-root params from a nested pytree save; the address derives from the name.

    Menagerie m19008 (3.0.1): a ``{"head": {"dense": {"bias": ...}}}`` params tree gave
    each param ``name`` = the last path segment under the root module, so the format3
    writer refused the address ``head.dense.bias`` as not derived from ``bias``.
    """

    params = {
        "body": {"w": jnp.ones((3, 4)), "b": jnp.zeros((4,))},
        "head": {"dense": {"w": jnp.ones((4, 2)), "b": jnp.zeros((2,))}},
    }

    def nested(tree: dict[str, Any], x: Any) -> Any:
        """Return a two-layer output from a nested params tree."""

        hidden = jnp.tanh(x @ tree["body"]["w"] + tree["body"]["b"])
        return hidden @ tree["head"]["dense"]["w"] + tree["head"]["dense"]["b"]

    trace = _trace_jax(nested, (params, jnp.ones((2, 3))))
    for param in trace.params:
        assert param.name == param.address

    path = tmp_path / "jax_nested_params.tlspec"
    trace.save(path, level="portable")
    loaded = tl.load(path)

    assert sorted(p.address for p in loaded.params) == sorted(p.address for p in trace.params)
    assert "head.dense.b" in {p.address for p in loaded.params}


def test_jax_capture_index_map_survives_recurrent_relabeling() -> None:
    """JAX capture-index labels should reflect final recurrent pass labels."""

    trace = _trace_jax(
        _scan_recurrent,
        (None, jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float32)),
    )
    capture_to_label = trace.jax_capture_index_to_final_op_label
    outvar_to_capture = trace.jax_outvar_key_to_capture_index
    body_add_labels = [
        capture_to_label[capture.index]
        for capture in trace.jax_equation_captures
        if capture.primitive == "add" and "body" in capture.source_path
    ]

    assert set(capture_to_label) == {capture.index for capture in trace.jax_equation_captures}
    assert len(outvar_to_capture) == sum(
        len(capture.outvars) for capture in trace.jax_equation_captures
    )
    assert all(index in capture_to_label for index in outvar_to_capture.values())
    assert all(key.startswith(f"{index}:") for key, index in outvar_to_capture.items())
    assert [trace[label].pass_number for label in body_add_labels] == [1, 2, 3]
    assert len({trace[label].layer_label for label in body_add_labels}) == 1


def test_jax_capture_index_map_survives_selective_save_filtering() -> None:
    """JAX capture-index labels should remain usable after static-label save filtering."""

    trace = _trace_jax(
        _mlp,
        (_params(), jnp.ones((2, 3), dtype=jnp.float32)),
        save=tl.func("dot_general"),
    )
    capture_to_label = trace.jax_capture_index_to_final_op_label
    unsaved_capture_labels = {
        label for label in capture_to_label.values() if not trace[label].has_saved_activation
    }

    assert set(capture_to_label) == {capture.index for capture in trace.jax_equation_captures}
    assert all(label in trace.op_labels for label in capture_to_label.values())
    assert {
        trace[label].func_name
        for label in capture_to_label.values()
        if trace[label].out is not None
    } == {"dot_general"}
    assert unsaved_capture_labels
    assert all(trace[label].out is None for label in unsaved_capture_labels)


def test_jax_value_dependent_save_predicate_runs_post_capture() -> None:
    """A ``tl.where`` save predicate runs on the finished JAX trace instead of refusing."""

    trace = _trace_jax(
        _mlp,
        (_params(), jnp.ones((2, 3))),
        save=tl.where(lambda ctx: ctx.func_name == "dot_general"),
    )
    assert {op.func_name for op in trace.saved_ops} == {"dot_general"}


def test_jax_trace_unrolls_scan_and_groups_body_iterations() -> None:
    """``lax.scan`` should unroll with helper nodes and recurrent body grouping."""

    def uses_scan(params: dict[str, Any], xs: Any) -> Any:
        """Return carry and stacked ys from a simple scan."""

        def body(carry: Any, x_value: Any) -> tuple[Any, Any]:
            """Return one scan body step."""

            scaled = x_value * params["scale"]
            carry_next = carry + scaled
            y_value = carry_next - params["scale"]
            return carry_next, y_value

        return lax.scan(body, params["carry0"], xs)

    trace = _trace_jax(
        uses_scan,
        (
            {"scale": jnp.asarray(2.0, dtype=jnp.float32), "carry0": jnp.asarray(0.0)},
            jnp.arange(4, dtype=jnp.float32),
        ),
    )
    scan_reads = [
        op for op in trace._layer_list if op.annotations.get("jax_capture_kind") == "scan_read"
    ]
    scan_stacks = [
        op for op in trace._layer_list if op.annotations.get("jax_capture_kind") == "scan_stack"
    ]
    body_muls = [
        op
        for op in trace._layer_list
        if op.func_name == "mul" and "/body/" in op.annotations.get("jax_source_path", "")
    ]

    assert len(scan_reads) == 4
    assert len(scan_stacks) == 1
    assert len(body_muls) == 4
    assert {op.layer_label for op in body_muls} == {body_muls[0].layer_label}
    assert [op.pass_number for op in body_muls] == [1, 2, 3, 4]
    assert {op.num_passes for op in body_muls} == {4}
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_keeps_two_scan_groups_separate() -> None:
    """Two scan sites with the same body primitive should not overgroup."""

    def two_scans(params: dict[str, Any], xs: Any) -> Any:
        """Return outputs from two separate scans."""

        def body(carry: Any, x_value: Any) -> tuple[Any, Any]:
            """Return one additive body step."""

            carry_next = carry + x_value
            return carry_next, carry_next

        _carry_a, ys_a = lax.scan(body, params["carry0"], xs)
        _carry_b, ys_b = lax.scan(body, params["carry1"], xs)
        return ys_a + ys_b

    trace = _trace_jax(
        two_scans,
        (
            {"carry0": jnp.asarray(0.0), "carry1": jnp.asarray(10.0)},
            jnp.arange(3, dtype=jnp.float32),
        ),
    )
    first_scan_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add" and "root/0:scan/" in op.annotations.get("jax_source_path", "")
    ]
    second_scan_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add" and "root/1:scan/" in op.annotations.get("jax_source_path", "")
    ]

    assert len(first_scan_adds) == 3
    assert len(second_scan_adds) == 3
    assert {op.layer_label for op in first_scan_adds}.isdisjoint(
        {op.layer_label for op in second_scan_adds}
    )
    assert {op.num_passes for op in first_scan_adds} == {3}
    assert {op.num_passes for op in second_scan_adds} == {3}
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_keeps_scan_body_primitive_separate_from_outside() -> None:
    """A primitive outside scan should not group with the scan body primitive."""

    def scan_then_add(params: dict[str, Any], xs: Any) -> Any:
        """Return scan output followed by an outside add."""

        def body(carry: Any, x_value: Any) -> tuple[Any, Any]:
            """Return one additive body step."""

            carry_next = carry + x_value
            return carry_next, carry_next

        _carry, ys = lax.scan(body, params["carry0"], xs)
        return ys + params["bias"]

    trace = _trace_jax(
        scan_then_add,
        (
            {"carry0": jnp.asarray(0.0), "bias": jnp.asarray(1.0)},
            jnp.arange(3, dtype=jnp.float32),
        ),
    )
    body_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add" and "/body/" in op.annotations.get("jax_source_path", "")
    ]
    outside_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add" and "/body/" not in op.annotations.get("jax_source_path", "")
    ]

    assert len(body_adds) == 3
    assert len(outside_adds) == 1
    assert {op.layer_label for op in body_adds}.isdisjoint({op.layer_label for op in outside_adds})
    assert {op.num_passes for op in body_adds} == {3}
    assert outside_adds[0].num_passes == 1
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_scan_reject_policy_and_max_unroll_region_fallback() -> None:
    """JAX scan policy controls historical rejection and over-cap region fallback."""

    def uses_scan(params: dict[str, Any], xs: Any) -> Any:
        """Return a scan output."""

        def body(carry: Any, x_value: Any) -> tuple[Any, Any]:
            """Return one additive body step."""

            carry_next = carry + x_value
            return carry_next, carry_next

        return lax.scan(body, params["carry0"], xs)

    args = ({"carry0": jnp.asarray(0.0)}, jnp.arange(4, dtype=jnp.float32))

    with pytest.raises(ValueError, match="unsupported nested primitive: scan"):
        _trace_jax(uses_scan, args, jax_control_flow="reject")
    trace = _trace_jax(uses_scan, args, jax_max_control_flow_unroll=3)
    region_ops = _jax_region_ops(trace, "scan")

    assert [op.annotations.get("jax_capture_kind") for op in region_ops] == [
        "region",
        "region_output",
        "region_output",
    ]
    assert trace.validate_forward_pass([]).state == "unverified"


def test_jax_trace_unrolls_cond_executed_branch_with_control_edge() -> None:
    """``lax.cond`` should capture only the executed branch behind a decision node."""

    def uses_cond(params: dict[str, Any], x: Any) -> Any:
        """Return a conditional JAX result."""

        return lax.cond(
            x.sum() > 0,
            lambda y: (y @ params["w1"]) + params["b1"],
            lambda y: (y @ params["w1"]) - params["b1"],
            x,
        )

    trace = _trace_jax(uses_cond, (_params(), jnp.ones((2, 3), dtype=jnp.float32)))
    decisions = [
        op for op in trace._layer_list if op.annotations.get("jax_capture_kind") == "cond_decision"
    ]
    branch_ops = [
        op for op in trace._layer_list if "/branch=1/" in op.annotations.get("jax_source_path", "")
    ]
    other_branch_ops = [
        op for op in trace._layer_list if "/branch=0/" in op.annotations.get("jax_source_path", "")
    ]

    assert len(decisions) == 1
    assert decisions[0].out.item() == 1
    assert branch_ops
    assert not other_branch_ops
    # Torch parity: a control-parent reference resolves through the
    # CONDITIONAL label map (bare ``layer_label`` for a single-pass
    # referenced op, like this decision node; pass-qualified ``label`` only
    # for a multi-pass one -- see dbfd72d51's identical fix).
    assert {decisions[0].layer_label} <= set().union(
        *(_control_parent_labels(op) for op in branch_ops)
    )
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_unrolls_while_and_groups_iterations() -> None:
    """``lax.while_loop`` should unroll cond/body frames and group repeated body ops."""

    def uses_while(params: dict[str, Any], x: Any) -> Any:
        """Return a while-loop accumulator."""

        def condition(state: tuple[Any, Any]) -> Any:
            """Return whether the carry should continue."""

            i_value, _acc = state
            return i_value < params["limit"]

        def body(state: tuple[Any, Any]) -> tuple[Any, Any]:
            """Return one loop body update."""

            i_value, acc = state
            return i_value + 1, acc + params["step"]

        return lax.while_loop(condition, body, (jnp.asarray(0, dtype=jnp.int32), x))[1]

    trace = _trace_jax(
        uses_while,
        (
            {"limit": jnp.asarray(3, dtype=jnp.int32), "step": jnp.ones((2, 3))},
            jnp.zeros((2, 3), dtype=jnp.float32),
        ),
    )
    decisions = [
        op for op in trace._layer_list if op.annotations.get("jax_capture_kind") == "while_decision"
    ]
    cond_ops = [
        op
        for op in trace._layer_list
        if ":while/iter=" in op.annotations.get("jax_source_path", "")
        and "/cond/" in op.annotations.get("jax_source_path", "")
    ]
    body_adds = [
        op
        for op in trace._layer_list
        if op.func_name == "add" and "/body/" in op.annotations.get("jax_source_path", "")
    ]

    assert len(decisions) == 1
    assert decisions[0].out[0].item() == 3
    assert decisions[0].out[1].item() is False
    assert len(cond_ops) >= 4
    assert body_adds
    assert any(op.num_passes == 3 for op in body_adds)
    # Torch parity: see the identical fix for
    # test_jax_trace_unrolls_cond_executed_branch_with_control_edge.
    assert all(
        decisions[0].layer_label in _control_parent_labels(op) for op in (*cond_ops, *body_adds)
    )
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_while_zero_iteration_uses_initial_carry() -> None:
    """A zero-iteration ``lax.while_loop`` should return the initial carry."""

    def zero_while(params: dict[str, Any], x: Any) -> Any:
        """Return the initial carry because the condition starts false."""

        def condition(state: tuple[Any, Any]) -> Any:
            """Return whether the carry should continue."""

            i_value, _acc = state
            return i_value < params["limit"]

        def body(state: tuple[Any, Any]) -> tuple[Any, Any]:
            """Return one loop body update."""

            i_value, acc = state
            return i_value + 1, acc + 1.0

        return lax.while_loop(condition, body, (jnp.asarray(0, dtype=jnp.int32), x))[1]

    trace = _trace_jax(
        zero_while,
        ({"limit": jnp.asarray(0, dtype=jnp.int32)}, jnp.ones((2, 3), dtype=jnp.float32)),
    )
    decisions = [
        op for op in trace._layer_list if op.annotations.get("jax_capture_kind") == "while_decision"
    ]
    body_ops = [
        op for op in trace._layer_list if "/body/" in op.annotations.get("jax_source_path", "")
    ]

    assert len(decisions) == 1
    assert decisions[0].out[0].item() == 0
    assert decisions[0].out[1].item() is False
    assert not body_ops
    assert jnp.array_equal(trace[trace.output_layers[0]].out, jnp.ones((2, 3), dtype=jnp.float32))
    assert trace.validate_forward_pass([]) is True


def test_jax_trace_while_max_unroll_region_fallback() -> None:
    """``lax.while_loop`` should region-fallback when unrolling exceeds the cap."""

    def guarded_while(params: dict[str, Any], x: Any) -> Any:
        """Return a while-loop accumulator."""

        def condition(state: tuple[Any, Any]) -> Any:
            """Return whether the carry should continue."""

            i_value, _acc = state
            return i_value < params["limit"]

        def body(state: tuple[Any, Any]) -> tuple[Any, Any]:
            """Return one loop body update."""

            i_value, acc = state
            return i_value + 1, acc + 1.0

        return lax.while_loop(condition, body, (jnp.asarray(0, dtype=jnp.int32), x))[1]

    trace = _trace_jax(
        guarded_while,
        ({"limit": jnp.asarray(4, dtype=jnp.int32)}, jnp.zeros((2, 3))),
        jax_max_control_flow_unroll=2,
    )
    region_ops = _jax_region_ops(trace, "while")

    assert [op.annotations.get("jax_capture_kind") for op in region_ops] == [
        "region",
        "region_output",
        "region_output",
    ]
    assert trace.validate_forward_pass([]).state == "unverified"


def test_jax_trace_records_hidden_consts_as_constant_ops() -> None:
    """Closure constants are recorded ``constant`` source ops (shared constants rule)."""

    hidden = jnp.ones((3, 3))

    def uses_hidden(params: dict[str, Any], x: Any) -> Any:
        """Return a result using a closure constant."""

        del params
        return x @ hidden

    trace = _trace_jax(uses_hidden, ({}, jnp.ones((2, 3))))
    constants = [op for op in trace._layer_list if op.func_name == "constant"]
    assert len(constants) == 1
    assert constants[0].out is not None
    assert tuple(constants[0].parents or ()) == ()
    dot = next(op for op in trace._layer_list if op.func_name == "dot_general")
    assert constants[0].layer_label in dot.parents or constants[0].label in dot.parents
    assert trace.validate_forward_pass([]) is True


def test_jax_capture_options_does_not_reject_the_whole_object() -> None:
    """N5: ``capture=CaptureOptions(...)`` must not raise "does not support: capture".

    ``JAXBackend.capture_trace`` had no ``capture`` parameter, so the grouped
    object fell into its ``**kwargs`` catch-all and tripped the generic
    extra-kwarg rejection naming the whole option, regardless of which (if
    any) field was actually unsupported.
    """

    trace = tl.trace(
        cast(Any, _mlp),
        (_params(), jnp.ones((2, 3))),
        backend="jax",
        capture=tl.options.CaptureOptions(keep_orphans=True),
    )

    assert trace.provenance.backend == "jax"
    assert trace._num_ops > 0


def _failed_reasons(trace: Any) -> set[str]:
    """Return the reasons of every failed decision on the trace's replay status.

    Parameters
    ----------
    trace
        Validated JAX trace.

    Returns
    -------
    set[str]
        Closed-list reasons recorded with ``decision == "failed"``.
    """

    status = trace.validation_replay_status
    return {
        str(record["reason"])
        for record in status.decisions
        if record["decision"] == "failed" and record.get("reason") is not None
    }


def test_jax_validation_fails_when_saved_output_dtype_drifts_with_equal_values() -> None:
    """A saved payload whose dtype drifted is a replay mismatch even when values agree."""

    def plus_one(_: None, x: Any) -> Any:
        """Return ``x + 1`` so every value is exact in a narrower float dtype."""

        return x + 1.0

    trace = _trace_jax(plus_one, (None, jnp.ones((2, 3), dtype=jnp.float32)))
    add_op = _jax_equation_op(trace, "add")
    narrowed = add_op.out.astype(jnp.float16)
    assert bool(jnp.all(narrowed.astype(jnp.float32) == add_op.out))

    add_op._internal_set("out", narrowed)

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert "replay_mismatch" in _failed_reasons(trace)


def test_jax_validation_fails_when_output_ignores_its_parent() -> None:
    """An equation whose output does not depend on its graph parent fails perturbation."""

    def vanishing(_: None, x: Any) -> Any:
        """Return an output that is zero for every input (``x * 0.0`` is a proved annihilator)."""

        return x - x

    trace = _trace_jax(vanishing, (None, jnp.ones((2, 3), dtype=jnp.float32)))

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert "perturbation_insensitive" in _failed_reasons(trace)


def test_jax_validation_reports_capture_count_drift_as_inconsistent() -> None:
    """Dropping one equation capture is named ``capture_inconsistent``, not a crash."""

    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))))
    captures = tuple(trace.jax_equation_captures)
    assert len(captures) > 1
    trace.jax_equation_captures = captures[:-1]

    assert trace.validate_forward_pass([], validate_metadata=False) is False
    assert "capture_inconsistent" in _failed_reasons(trace)
    assert "metadata_invariant_exception" not in _failed_reasons(trace)


def test_jax_validation_runs_metadata_invariants_before_replay() -> None:
    """The validation entry runs the backend-neutral invariants before any replay.

    A one-sided child edge is invisible to equation replay (which reads
    parents only), so only the invariant pass can refuse this trace.
    """

    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))))
    tanh_op = _jax_equation_op(trace, "tanh")
    input_op = next(op for op in trace._layer_list if op.is_input)
    assert input_op.layer_label not in tanh_op.children
    tanh_op.children = (*tanh_op.children, input_op.layer_label)

    assert trace.validate_forward_pass([]) is False
    status = trace.validation_replay_status
    assert status.state == "failed"
    assert "MetadataInvariantError" in status.message
    assert "metadata_invariant_exception" in _failed_reasons(trace)


def test_jax_sparse_validation_fails_when_witness_is_missing() -> None:
    """Deleting a dropped equation's private witness makes replay fail closed."""
    trace = _trace_jax(_mlp, (_params(), jnp.ones((2, 3))), save=tl.func("dot_general"))
    witnesses = trace._selective_save_hidden_payloads
    assert witnesses.store._files
    Path(next(iter(witnesses.store._files.values()))).unlink()
    assert trace.validate_forward_pass([]) is False


def test_private_jax_witness_preserves_random_key_implementation_and_bits(tmp_path: Path) -> None:
    """A typed key survives its private disk round trip with its original PRNG."""
    from torchlens.backends.jax._sparse_capture import _read_witness, _write_witness

    path = str(tmp_path / "key")
    key = random.split(random.key(42, impl="rbg"), 2)
    _write_witness(path, key)
    restored = _read_witness(path)
    assert restored.dtype == key.dtype
    assert jnp.array_equal(random.key_data(restored), random.key_data(key))


def test_jax_static_save_of_live_output_preserves_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A selected frame output and its released parents validate after one capture."""
    from torchlens.backends.jax import backend

    derive = backend._derive_and_run
    calls = 0

    def count_calls(*args: Any, **kwargs: Any) -> Any:
        """Count executions of the user forward."""
        nonlocal calls
        calls += 1
        return derive(*args, **kwargs)

    monkeypatch.setattr(backend, "_derive_and_run", count_calls)
    sample = jnp.arange(4, dtype=jnp.float32)
    trace = _trace_jax(lambda x: jnp.sin(x + 1), (sample,), save=tl.func("sin"))
    assert calls == 1
    assert [op.func_name for op in trace._layer_list if op.has_saved_activation] == ["sin"]
    assert jnp.array_equal(
        next(op.out for op in trace._layer_list if op.has_saved_activation), jnp.sin(sample + 1)
    )
    assert trace.validate_forward_pass([]) is True
