"""TensorFlow conformance models with independent NumPy value oracles.

Inventories are derived from the model definition in execution order, using
``Op.func_name``. A missing op is a capture defect, never a list edit.
Framework imports and checkpoint downloads occur only inside builders.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from importlib.machinery import PathFinder
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from packaging.version import Version

from .._adapters import RosterModel
from . import ecosystem_enabled

__tl_layer__ = "L9"

_RNG = np.random.default_rng(0)
_X24 = _RNG.standard_normal((2, 4)).astype(np.float32)
_W44 = (_RNG.standard_normal((4, 4)) * 0.5).astype(np.float32)
_B4 = _RNG.standard_normal((4,)).astype(np.float32)
# loop3's input, weight and bias are multiples of 1/8 or coarser: every product and partial
# sum of its matmul and bias add is exact in float32, so any summation order (the framework's
# kernel or NumPy's BLAS, which differ by CPU) gives the oracle's bits.
_LOOP_X = np.array([[0.5, -1.0, 0.25, 0.75], [-0.5, 0.25, 1.0, -0.25]], dtype=np.float32)
_LOOP_W = np.array(
    [
        [0.5, -0.25, 0.25, 0.0],
        [0.25, 0.5, -0.5, 0.25],
        [-0.25, 0.25, 0.5, 0.5],
        [0.5, 0.0, -0.25, 0.25],
    ],
    dtype=np.float32,
)
_LOOP_B = np.array([0.25, -0.25, 0.125, 0.5], dtype=np.float32)
_IMG = _RNG.standard_normal((1, 6, 6, 1)).astype(np.float32)


#: The boolean row traits ``_config`` accepts as keywords, all ``False`` by default.
_CONFIG_FLAGS = ("has_constants", "random_init")


def _config(
    family: str,
    builder: Callable[[], tuple[Any, Any]],
    ops: tuple[str, ...],
    intermediates: dict[str, np.ndarray | list[np.ndarray]],
    **flags: bool,
) -> dict[str, Any]:
    """Describe one config-built model without importing its framework.

    ``flags`` are the row traits in :data:`_CONFIG_FLAGS` (``has_constants``,
    ``random_init``); an unknown trait is a programming error.
    """
    unknown = sorted(set(flags) - set(_CONFIG_FLAGS))
    if unknown:
        raise ValueError(f"unknown roster row traits: {unknown}")
    return {
        "family": family,
        "realism": "config_built",
        "builder": builder,
        "checkpoint_evidence": "",
        "expected_op_kinds": ops,
        "expected_intermediates": intermediates,
        **{flag: flags.get(flag, False) for flag in _CONFIG_FLAGS},
        "group": "config_built",
    }


def _build_chain() -> tuple[Any, Any]:
    """Build the branching function root and its example input."""
    import tensorflow as tf

    def chain(v: Any) -> Any:
        """Add, branch into a product, and apply ReLU."""
        a = v + 1.0
        m = a * v
        return tf.nn.relu(m)

    return chain, tf.constant(_X24)


def _build_multi() -> tuple[Any, Any]:
    """Build the two-output function root and its example input."""
    import tensorflow as tf

    def multi(v: Any) -> Any:
        """Return a scalar reduction and a scaled array."""
        return tf.reduce_sum(v), v * 2.0

    return multi, tf.constant(_X24)


def _build_loop() -> tuple[Any, Any]:
    """Build three repeated affine/ReLU steps with closure constants."""
    import tensorflow as tf

    weights = tf.constant(_LOOP_W)
    bias = tf.constant(_LOOP_B)

    def loop(v: Any) -> Any:
        """Apply the same fixed affine transform three times."""
        for _ in range(3):
            v = tf.nn.relu(tf.matmul(v, weights) + bias)
        return v

    return loop, tf.constant(_LOOP_X)


def _build_norm() -> tuple[Any, Any]:
    """Build the moments/softmax function root and its example input."""
    import tensorflow as tf

    def norm_softmax(v: Any) -> Any:
        """Normalize each row, then compute its softmax."""
        mean, variance = tf.nn.moments(v, axes=[-1], keepdims=True)
        normalized = (v - mean) / tf.sqrt(variance + 1e-5)
        return tf.nn.softmax(normalized, axis=-1)

    return norm_softmax, tf.constant(_X24)


def _build_reshape() -> tuple[Any, Any]:
    """Build reshape/transpose/matmul with an in-forward ones tensor."""
    import tensorflow as tf

    def reshape_transpose(v: Any) -> Any:
        """Multiply the transposed reshape by literal ones."""
        return tf.matmul(tf.transpose(tf.reshape(v, [4, 2])), tf.ones([4, 1]))

    return reshape_transpose, tf.constant(_X24)


def _build_mlp() -> tuple[Any, Any]:
    """Build the seeded two-layer Keras MLP and its example input."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)
    model = keras.Sequential(
        [keras.Input((4,)), keras.layers.Dense(3, activation="relu"), keras.layers.Dense(2)]
    )
    return model, tf.constant(_X24)


def _build_shared() -> tuple[Any, Any]:
    """Build and warm a Keras model that calls one Dense layer twice."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)

    class Shared(keras.Model):
        """A shared affine layer with an intervening ReLU."""

        def __init__(self) -> None:
            super().__init__()
            self.lin = keras.layers.Dense(4)

        def call(self, v: Any) -> Any:
            """Reuse the same layer on both sides of ReLU."""
            return self.lin(tf.nn.relu(self.lin(v)))

    model = Shared()
    x = tf.constant(_X24)
    model(x)
    return model, x


def _build_cnn() -> tuple[Any, Any]:
    """Build the seeded convolution/pool/flatten/Dense Keras model."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)
    model = keras.Sequential(
        [
            keras.Input((6, 6, 1)),
            keras.layers.Conv2D(2, 3, padding="same", activation="relu"),
            keras.layers.MaxPool2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(3),
        ]
    )
    return model, tf.constant(_IMG)


def _moments_kinds() -> tuple[str, ...]:
    """Identify the installed variance formula without importing TensorFlow for collection."""
    legacy = ("Mean", "StopGradient", "SquaredDifference", "Mean")
    package = PathFinder.find_spec("tensorflow")
    if package is None or package.origin is None:
        return legacy
    source = Path(package.origin).parent / "python" / "ops" / "nn_impl.py"
    functions = ast.parse(source.read_text(encoding="utf-8")).body
    moments = next(
        node for node in functions if isinstance(node, ast.FunctionDef) and node.name == "moments"
    )
    calls = {
        node.func.attr
        for node in ast.walk(moments)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    if {"square", "maximum"} <= calls:
        return (
            "Mean",
            "StopGradient",
            "Sub",
            "Square",
            "Mean",
            "Mean",
            "Square",
            "Sub",
            "Cast",
            "Maximum",
        )
    if "squared_difference" in calls:
        return legacy
    raise ValueError("Unrecognized TensorFlow moments variance formula")


_MOMENTS_KINDS = _moments_kinds()


def _layer_norm_tail() -> tuple[str, ...]:
    """Return the exact affine operations after the Keras layer's two moments."""

    try:
        keras_version = Version(version("keras"))
    except PackageNotFoundError:
        # The roster is also inspected on framework-free installs.
        keras_version = None
    if keras_version is not None and keras_version >= Version("3.16.0"):
        # Keras 3.16 centers before scaling and broadcasts along the last axis.
        return ("AddV2", "Rsqrt", "ReadVariableOp", "Mul", "Sub", "Mul", "ReadVariableOp", "AddV2")
    return (
        "ReadVariableOp",
        "Reshape",
        "ReadVariableOp",
        "Reshape",
        "AddV2",
        "Rsqrt",
        "Mul",
        "Neg",
        "Mul",
        "AddV2",
        "Mul",
        "AddV2",
    )


def _build_nested() -> tuple[Any, Any]:
    """Build and warm a seeded nested residual Keras model."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)

    class Nested(keras.Model):
        """A nested Dense/GELU block with residual layer normalization."""

        def __init__(self) -> None:
            super().__init__()
            self.block = keras.Sequential([keras.layers.Dense(4), keras.layers.Activation("gelu")])
            self.ln = keras.layers.LayerNormalization()

        def call(self, v: Any) -> Any:
            """Normalize the sum of the input and the nested block."""
            return self.ln(v + self.block(v))

    model = Nested()
    x = tf.constant(_X24)
    model(x)
    return model, x


def _build_mobilenet() -> tuple[Any, Any]:
    """Load Keras ImageNet MobileNetV2 weights only when called."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)
    model = keras.applications.MobileNetV2(weights="imagenet", input_shape=(96, 96, 3))
    image = np.random.default_rng(0).standard_normal((1, 96, 96, 3)).astype(np.float32)
    return model, tf.constant(image)


def _build_efficientnet() -> tuple[Any, Any]:
    """Load Keras ImageNet EfficientNetB0 weights only when called."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(0)
    # The pretrained classifier requires 224x224; the feature model accepts 96x96 (minimum 32).
    model = keras.applications.EfficientNetB0(
        weights="imagenet", input_shape=(96, 96, 3), include_top=False
    )
    image = np.random.default_rng(0).standard_normal((1, 96, 96, 3)).astype(np.float32)
    return model, tf.constant(image)


#: The keras-hub BERT-Tiny preset (2 layers, hidden size 128) the text row loads,
#: pinned to version 3 of its Kaggle handle so a re-upload cannot move the weights.
_BERT_TINY_PRESET = "kaggle://keras/bert/keras/bert_tiny_en_uncased/3"
#: Eight WordPiece ids framed by ``[CLS]`` (101) and ``[SEP]`` (102).
_BERT_TOKEN_IDS = np.array([[101, 1996, 4248, 2829, 4419, 14523, 1012, 102]], dtype=np.int32)


def _build_bert_tiny() -> tuple[Any, Any]:
    """Load the keras-hub BERT-Tiny backbone only when called.

    The backbone returns a dict; the row wraps it so the model returns its two
    outputs as a list (sequence output, then pooled output), which the
    harness compares output by output.
    """
    import keras
    import keras_hub
    import tensorflow as tf

    keras.utils.set_random_seed(0)
    backbone = keras_hub.models.BertBackbone.from_preset(_BERT_TINY_PRESET)
    outputs = backbone.output
    model = keras.Model(backbone.input, [outputs["sequence_output"], outputs["pooled_output"]])
    example = {
        "token_ids": tf.constant(_BERT_TOKEN_IDS),
        "segment_ids": tf.zeros_like(_BERT_TOKEN_IDS),
        "padding_mask": tf.ones_like(_BERT_TOKEN_IDS),
    }
    return model, example


def _loop_intermediates() -> dict[str, np.ndarray | list[np.ndarray]]:
    """Compute every repeated affine/ReLU value with NumPy."""
    h = _LOOP_X
    matmuls, additions, relus = [], [], []
    for _ in range(3):
        matmuls.append(h @ _LOOP_W)
        additions.append(matmuls[-1] + _LOOP_B)
        h = np.maximum(additions[-1], 0)
        relus.append(h)
    return {"input": _LOOP_X, "MatMul": matmuls, "AddV2": additions, "Relu": relus}


def _norm_intermediates() -> dict[str, np.ndarray | list[np.ndarray]]:
    """Compute the captured moments decomposition and stable softmax."""
    mean = _X24.mean(-1, keepdims=True)
    centered = _X24 - mean
    squared = centered * centered
    mean_squared = squared.mean(-1, keepdims=True)
    values: dict[str, np.ndarray | list[np.ndarray]]
    if "Maximum" in _MOMENTS_KINDS:
        residual = centered.mean(-1, keepdims=True)
        correction = residual * residual
        corrected = mean_squared - correction
        zero = np.array(0, dtype=_X24.dtype)
        variance = np.maximum(corrected, zero)
        values = {
            "Mean": [mean, mean_squared, residual],
            "Square": [squared, correction],
            "Sub": [centered, corrected, centered],
            "Cast": zero,
            "Maximum": variance,
        }
    else:
        variance = mean_squared
        values = {"Mean": [mean, variance], "SquaredDifference": squared, "Sub": centered}
    adjusted = variance + 1e-5
    denominator = np.sqrt(adjusted)
    normalized = centered / denominator
    exponential = np.exp(normalized - normalized.max(-1, keepdims=True))
    return {
        "input": _X24,
        **values,
        "StopGradient": mean,
        "AddV2": adjusted,
        "Sqrt": denominator,
        "RealDiv": normalized,
        "Softmax": exponential / exponential.sum(-1, keepdims=True),
    }


ROW_SPECS: tuple[dict[str, Any], ...] = (
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "chain_branch_function",
        _build_chain,
        ("input", "AddV2", "Mul", "Relu"),
        {
            "input": _X24,
            "AddV2": _X24 + 1,
            "Mul": (_X24 + 1) * _X24,
            "Relu": np.maximum((_X24 + 1) * _X24, 0),
        },
    ),
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "multi_output_function",
        _build_multi,
        ("input", "Sum", "Mul"),
        {"input": _X24, "Sum": np.asarray(_X24.sum()), "Mul": _X24 * 2},
    ),
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "loop3_function",
        _build_loop,
        # The closure weight and bias are ``constant`` source ops, each emitted
        # when the first op that reads it is captured (shared constants rule).
        ("input", "constant", "MatMul", "constant", "AddV2", "Relu")
        + ("MatMul", "AddV2", "Relu") * 2,
        _loop_intermediates(),
        has_constants=True,
    ),
    # Confirmed by a capture: fn_norm_softmax.
    _config(
        "norm_softmax_function",
        _build_norm,
        (
            "input",
            *_MOMENTS_KINDS,
            "Sub",
            "AddV2",
            "Sqrt",
            "RealDiv",
            "Softmax",
        ),
        _norm_intermediates(),
    ),
    # Confirmed by a capture: fn_reshape_transpose.
    _config(
        "reshape_transpose_function",
        _build_reshape,
        ("input", "Reshape", "Transpose", "Fill", "MatMul"),
        {
            "input": _X24,
            "Reshape": _X24.reshape(4, 2),
            "Transpose": _X24.reshape(4, 2).T,
            "Fill": np.ones((4, 1), np.float32),
            "MatMul": _X24.reshape(4, 2).T @ np.ones((4, 1), np.float32),
        },
        has_constants=True,
    ),
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "mlp_module",
        _build_mlp,
        (
            "input",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
            "Relu",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
        ),
        {},
        random_init=True,
    ),
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "shared_weight_module",
        _build_shared,
        (
            "input",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
            "Relu",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
        ),
        {},
        random_init=True,
    ),
    # inventory derived from the definition, not yet confirmed by a capture
    _config(
        "cnn_module",
        _build_cnn,
        (
            "input",
            "ReadVariableOp",
            "Conv2D",
            "ReadVariableOp",
            "Reshape",
            "Squeeze",
            "BiasAdd",
            "Relu",
            "MaxPool",
            "Shape",
            "Reshape",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
        ),
        {},
        random_init=True,
    ),
    # Confirmed by a capture: mod_nested_residual, including repeated op kinds.
    _config(
        "nested_residual_module",
        _build_nested,
        (
            "input",
            "ReadVariableOp",
            "MatMul",
            "ReadVariableOp",
            "BiasAdd",
            "Mul",
            "Neg",
            "Mul",
            "Erfc",
            "Mul",
            "AddV2",
            *_MOMENTS_KINDS,
            *_layer_norm_tail(),
        ),
        {},
        random_init=True,
    ),
    {
        "family": "mobilenet_v2_imagenet",
        "realism": "pretrained",
        "builder": _build_mobilenet,
        "checkpoint_evidence": (
            "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96.h5; sha256:<unverified>"
        ),
        "expected_op_kinds": None,
        "expected_intermediates": {},
        "has_constants": False,
        "random_init": True,
        "group": "ecosystem",
    },
    {
        "family": "efficientnet_b0_imagenet",
        "realism": "pretrained",
        "builder": _build_efficientnet,
        # Keras pins an MD5, not a SHA256; do not mislabel it as stronger evidence.
        "checkpoint_evidence": (
            "efficientnetb0_notop.h5; md5:50bc09e76180e00e4465e1a485ddc09d; sha256:<unverified>"
        ),
        "expected_op_kinds": None,
        "expected_intermediates": {},
        "has_constants": True,
        "random_init": True,
        "group": "ecosystem",
    },
    {
        "family": "bert_tiny_en_uncased_keras_hub",
        "realism": "pretrained",
        "builder": _build_bert_tiny,
        "checkpoint_evidence": (
            "kaggle:keras/bert/keras/bert_tiny_en_uncased/3 model.weights.h5; "
            "sha256:6c45fb588a10511922476751b2f01581a168631784d090858a1ad42ce8e87eaa"
        ),
        "expected_op_kinds": None,
        "expected_intermediates": {},
        # The attention softmax adds the padding mask scaled by a Python
        # large-negative scalar, a constant no recorded op produces.
        "has_constants": True,
        "random_init": False,
        "group": "ecosystem",
    },
)

CONFIG_BUILT_FAMILIES: tuple[str, ...] = tuple(
    spec["family"] for spec in ROW_SPECS if spec["group"] == "config_built"
)
ECOSYSTEM_FAMILIES: tuple[str, ...] = tuple(
    spec["family"] for spec in ROW_SPECS if spec["group"] == "ecosystem"
)


def config_built_roster() -> tuple[RosterModel, ...]:
    """The per-change rows: no network, no claim."""
    return tuple(RosterModel(**spec) for spec in ROW_SPECS if spec["group"] == "config_built")


def ecosystem_roster() -> tuple[RosterModel, ...]:
    """The pinned pretrained rows that can run (parked families are declared, not run)."""
    parked: tuple[str, ...] = ()
    return tuple(
        RosterModel(**spec)
        for spec in ROW_SPECS
        if spec["group"] == "ecosystem" and spec["family"] not in parked
    )


def roster() -> tuple[RosterModel, ...]:
    """The scored roster: config-built rows, plus ecosystem rows when switched on.

    Constructs no model and downloads nothing; builders do that when called.
    """
    if ecosystem_enabled():
        return config_built_roster() + ecosystem_roster()
    return config_built_roster()
