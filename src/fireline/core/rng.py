"""Deterministic, order-independent RNG stream management.

Named child streams are derived from ``(master_seed, SHA-256(stream_name))``
using ``numpy.random.SeedSequence``, so adding a new module or calling streams
in a different order never shifts an existing stream's random sequence.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


def _stream_entropy(stream_name: str) -> int:
    if not isinstance(stream_name, str) or not stream_name.strip():
        raise ValueError("stream_name must be a non-empty string.")
    digest = hashlib.sha256(stream_name.encode("utf-8")).digest()
    return int.from_bytes(digest[:16], byteorder="big", signed=False)


@dataclass
class RNGManager:
    """Manages reproducible, isolated NumPy Generators keyed by stream name."""

    master_seed: int
    _streams: dict[str, np.random.Generator] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int):
            raise ValueError(f"master_seed must be an int, got {self.master_seed!r}")
        if self.master_seed < 0:
            raise ValueError(f"master_seed must be non-negative, got {self.master_seed!r}")

    def spawn(self, stream_name: str) -> np.random.Generator:
        """Return a fresh independent Generator for ``stream_name``.

        Repeated calls with the same ``stream_name`` and ``master_seed`` produce
        identical initial Generator states.
        """
        entropy = (self.master_seed, _stream_entropy(stream_name))
        return np.random.default_rng(np.random.SeedSequence(entropy))

    def get(self, stream_name: str) -> np.random.Generator:
        """Return a cached stateful Generator for ``stream_name``."""
        if stream_name not in self._streams:
            self._streams[stream_name] = self.spawn(stream_name)
        return self._streams[stream_name]

    def stream_names(self) -> tuple[str, ...]:
        """Return sorted names of currently cached streams."""
        return tuple(sorted(self._streams.keys()))
