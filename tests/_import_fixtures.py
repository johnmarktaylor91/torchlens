"""Fixtures for tests that need a fresh import of a specific package."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager

import pytest


@contextmanager
def _without_module(name: str) -> Iterator[None]:
    """Restore the module tree and its parent binding, including prior absence."""

    prefix = name + "."
    saved = {k: v for k, v in sys.modules.copy().items() if k == name or k.startswith(prefix)}
    parent_name, _, leaf = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    missing = object()
    binding = vars(parent).pop(leaf, missing) if parent is not None else missing
    for key in saved:
        del sys.modules[key]
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key == name or key.startswith(prefix):
                del sys.modules[key]
        sys.modules.update(saved)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            if binding is missing:
                vars(parent).pop(leaf, None)
            else:
                vars(parent)[leaf] = binding


@pytest.fixture
def drop_module() -> Iterator[Callable[[str], None]]:
    """Allow fresh imports while restoring each displaced tree after the test."""

    with ExitStack() as stack:

        def drop(name: str) -> None:
            stack.enter_context(_without_module(name))

        yield drop
