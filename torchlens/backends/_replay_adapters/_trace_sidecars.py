"""Read optional runtime records used by replay and gradient probes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..._data_classes.trace import Trace
    from ..mlx._capture_records import MLXOpCapture
    from ..paddle.backend import PaddleOpCapture


def _mlx_captures(trace: Trace) -> Sequence[MLXOpCapture]:
    """Return MLX captures, or an empty sequence when the runtime records are absent."""

    try:
        captures: Sequence[MLXOpCapture] | None = trace._mlx_op_captures
    except AttributeError:
        return ()
    return captures or ()


def _paddle_captures(trace: Trace) -> Sequence[PaddleOpCapture]:
    """Return Paddle captures, or an empty sequence when the runtime records are absent."""

    try:
        captures: Sequence[PaddleOpCapture] | None = trace._paddle_op_captures
    except AttributeError:
        return ()
    return captures or ()


def _hidden_payloads(trace: Trace) -> Mapping[str, Any]:
    """Return the raw payloads retained by selective save, when available."""

    try:
        payloads: Mapping[str, Any] = trace._selective_save_hidden_payloads
    except AttributeError:
        return {}
    return payloads
