"""Private on-disk replay witnesses shared by selective capture backends."""

from __future__ import annotations

import shutil
import tempfile
import weakref
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any


class _SpillStore(Mapping[str, Any]):
    """Read-only mapping from op labels to spilled backend witnesses.

    Values are written once with :meth:`put` and loaded from disk on each
    lookup, so holding the store costs no device memory. The spill directory is
    removed when the store is garbage collected or :meth:`close` is called.
    Copies of a trace share the store (``copy`` and ``deepcopy`` return it).

    Parameters
    ----------
    save, load
        Backend serialization and deserialization functions.
    """

    def __init__(
        self,
        save: Callable[[str, Any], None],
        load: Callable[[str], Any],
        *,
        allow_memory_fallback: bool = False,
    ) -> None:
        self._allow_memory_fallback = allow_memory_fallback
        self._save = save
        self._load = load
        self._dir = Path(tempfile.mkdtemp(prefix="torchlens-replay-spill-"))
        self._files: dict[str, str] = {}
        self._memory: dict[str, Any] = {}
        self._finalizer = weakref.finalize(self, shutil.rmtree, str(self._dir), True)

    def put(self, label: str, value: Any) -> None:
        """Spill one realized witness under ``label``."""

        path = str(self._dir / f"{len(self._files) + len(self._memory)}.safetensors")
        try:
            self._save(path, value)
        except (TypeError, ValueError, RuntimeError):
            if not self._allow_memory_fallback:
                raise
            # MLX retains native dtypes its safetensors codec cannot serialize.
            self._memory[label] = value
            return
        self._files[label] = path

    def alias(self, label: str, existing: str) -> None:
        """Make ``label`` resolve to the witness stored under ``existing``."""

        if existing in self._files:
            self._files[label] = self._files[existing]
        elif existing in self._memory:
            self._memory[label] = self._memory[existing]

    def alias_final_labels(self, ops: Any) -> None:
        """Make each op's final label resolve to the witness stored under its raw label."""

        for op in ops:
            if isinstance(op.label, str) and isinstance(op._label_raw, str):
                self.alias(op.label, op._label_raw)

    @property
    def in_memory_count(self) -> int:
        """Number of witnesses kept in memory because they could not spill."""

        return len(set(map(id, self._memory.values())))

    def __getitem__(self, label: str) -> Any:
        if label in self._memory:
            return self._memory[label]
        return self._load(self._files[label])

    def __iter__(self) -> Iterator[str]:
        yield from self._files
        yield from self._memory

    def __len__(self) -> int:
        return len(self._files) + len(self._memory)

    def __contains__(self, label: object) -> bool:
        return label in self._files or label in self._memory

    def __copy__(self) -> _SpillStore:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _SpillStore:
        return self

    def close(self) -> None:
        """Remove the spill directory now."""

        self._finalizer()
