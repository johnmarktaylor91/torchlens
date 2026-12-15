"""Perturbation evidence for fully saturated in-place clamps and hardtanh.

The clamp crossing rule moved a saturated ``clamp`` input back inside its bounds,
but it matched only the out-of-place name. A fully saturated ``x.clamp_(lo, hi)``
fell to the generic draw: the saved-range values and the unit steps all stayed
saturated, so the live input edge looked dead and forward validation failed
(Nightly of 13 Dec 2026, ``test_slice_write_programs_validate``). The in-place
spellings now take the same crossing values. Each live edge must validate; a
replay that ignores its recorded input (a planted capture bug) must still fail
the perturbation check.

``F.hardtanh_`` records as ``hardtanh_`` and saturates the same way, so it takes the
hardtanh crossing values too. The ``inplace=True`` keyword spellings of ``F.hardtanh``,
``nn.Hardtanh`` and ``F.hardsigmoid`` record under the out-of-place names, so each case
below names the ``func_name`` capture records for it; the planted bug keys on that name.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchlens as tl
from torchlens._data_classes.trace import Trace
from torchlens.validation import last_validation_failure

_WRITES: dict[str, tuple[Callable[[torch.Tensor], Any], str]] = {
    "clamp_": (lambda y: y.clamp_(-0.5, 0.5), "clamp_"),
    "clip_": (lambda y: y.clip_(-0.5, 0.5), "clip_"),
    "hardtanh_": (lambda y: F.hardtanh_(y, -0.5, 0.5), "hardtanh_"),
    "hardtanh_inplace_kwarg": (lambda y: F.hardtanh(y, -0.5, 0.5, inplace=True), "hardtanh"),
    "Hardtanh_module_inplace": (nn.Hardtanh(-0.5, 0.5, inplace=True), "hardtanh"),
    "hardsigmoid_inplace_kwarg": (lambda y: F.hardsigmoid(y, inplace=True), "hardsigmoid"),
}
"""Each in-place write and the ``func_name`` capture records for it."""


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
            _WRITES[self.name][0](y)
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
    func_name = _WRITES[name][1]
    planted_labels = _plant(monkeypatch, func_name)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict = tl.validate(_SaturatedInPlace(name).eval(), _input(), scope="forward", seed=0)

    assert planted_labels, f"no {func_name} op was planted; the test proves nothing"
    assert any(
        issubclass(w.category, tl.errors.TorchLensWarning)
        and "tl.validate FAILED" in str(w.message)
        for w in caught
    )
    failure = last_validation_failure()
    assert verdict is False
    assert failure is not None and failure.check_name == "perturbation"
    assert failure.func_name == func_name
