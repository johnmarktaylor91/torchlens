"""Perturbation evidence for fully saturated in-place clamps.

The clamp crossing rule moved a saturated ``clamp`` input back inside its bounds,
but it matched only the out-of-place name. A fully saturated ``x.clamp_(lo, hi)``
fell to the generic draw: the saved-range values and the unit steps all stayed
saturated, so the live input edge looked dead and forward validation failed
(Nightly of 13 Dec 2026, ``test_slice_write_programs_validate``). The in-place
spellings now take the same crossing values. Each live edge must validate; a
replay that ignores its recorded input (a planted capture bug) must still fail
the perturbation check.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchlens as tl
from torchlens._data_classes.trace import Trace
from torchlens.validation import last_validation_failure

_WRITES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "clamp_": lambda y: y.clamp_(-0.5, 0.5),
    "clip_": lambda y: y.clip_(-0.5, 0.5),
    "hardtanh_": lambda y: F.hardtanh(y, -0.5, 0.5, inplace=True),
    "hardsigmoid_": lambda y: F.hardsigmoid(y, inplace=True),
}


class _SaturatedInPlace(nn.Module):
    """Every element sits far above the upper bound before the in-place write."""

    def __init__(self, name: str, integer: bool = False) -> None:
        super().__init__()
        self.name = name
        self.integer = integer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.abs() + 5.0
        if self.integer:
            y = y.long()
            y.clamp_(0, 3)
        else:
            _WRITES[self.name](y)
        return y * 2


def _input() -> torch.Tensor:
    return torch.tensor([[0.2, -1.3, 0.7], [2.1, -0.4, 0.05]])


@pytest.mark.parametrize("name", sorted(_WRITES))
def test_saturated_inplace_clamp_validates(name: str) -> None:
    model = _SaturatedInPlace(name).eval()
    assert tl.validate(model, _input(), scope="forward", seed=0) is True


def test_saturated_integer_inplace_clamp_validates() -> None:
    model = _SaturatedInPlace("clamp_", integer=True).eval()
    assert tl.validate(model, _input(), scope="forward", seed=0) is True


def _frozen_input(func: Callable[..., Any], frozen: torch.Tensor) -> Callable[..., Any]:
    """Wrap ``func`` into a capture bug that replays its recorded input only."""

    def planted(*args: Any, **kwargs: Any) -> Any:
        return func(frozen.clone(), *args[1:], **kwargs)

    return planted


def _plant(monkeypatch: pytest.MonkeyPatch, func_name: str) -> list[str]:
    """Make every ``func_name`` op ignore the input it is replayed with."""

    planted_labels: list[str] = []
    original = Trace.validate_forward_pass

    def validate_with_plant(trace: Trace, *args: Any, **kwargs: Any) -> Any:
        for op in trace._layer_list:
            if op.func_name == func_name:
                op.func = _frozen_input(op.func, op.call.saved_args[0].clone())
                planted_labels.append(op.label)
        return original(trace, *args, **kwargs)

    monkeypatch.setattr(Trace, "validate_forward_pass", validate_with_plant)
    return planted_labels


@pytest.mark.parametrize("name", sorted(_WRITES))
def test_replay_ignoring_its_input_fails(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    planted_labels = _plant(monkeypatch, name)

    with pytest.warns(tl.errors.TorchLensWarning, match="tl.validate FAILED"):
        verdict = tl.validate(_SaturatedInPlace(name).eval(), _input(), scope="forward", seed=0)

    failure = last_validation_failure()
    assert planted_labels, "no op was planted; the test proves nothing"
    assert verdict is False
    assert failure is not None and failure.check_name == "perturbation"
    assert failure.func_name == name
