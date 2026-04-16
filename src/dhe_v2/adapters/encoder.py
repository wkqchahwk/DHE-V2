from __future__ import annotations

from array import array
import heapq
import math
import random
from typing import Sequence

from ..core.config import EncoderConfig

try:
    import numpy as np
except ImportError:  # pragma: no cover - fallback path remains tested implicitly
    np = None


class DenseToSDREncoder:
    def __init__(self, config: EncoderConfig):
        self.config = config
        self.backend = self._resolve_backend(config.backend)
        rng = random.Random(config.seed)
        scale = math.sqrt(config.input_dim)

        if self.backend == "numpy":
            projection = [
                rng.uniform(-1.0, 1.0) / scale
                for _ in range(config.input_dim * config.sdr_size)
            ]
            self.projection = np.asarray(projection, dtype=np.float32).reshape(
                config.input_dim,
                config.sdr_size,
            )
        else:
            self.projection = array(
                "f",
                (
                    rng.uniform(-1.0, 1.0) / scale
                    for _ in range(config.input_dim * config.sdr_size)
                ),
            )

    def encode(self, dense: Sequence[float]) -> tuple[int, ...]:
        if len(dense) != self.config.input_dim:
            raise ValueError(
                f"Expected dense input with shape {(self.config.input_dim,)}, got {(len(dense),)}"
            )

        if self.backend == "numpy":
            return self._encode_numpy(dense)

        sparse_values = self._extract_sparse_values(dense)
        norm = math.sqrt(sum(value * value for _, value in sparse_values))
        inv_norm = 1.0 / norm if norm > 0 else 1.0

        logits = [0.0] * self.config.sdr_size
        projection = self.projection
        sdr_size = self.config.sdr_size
        for row, raw_value in sparse_values:
            value = raw_value * inv_norm
            base = row * sdr_size
            for column in range(sdr_size):
                logits[column] += value * projection[base + column]

        active_bits = self.config.active_bits
        topk = heapq.nlargest(active_bits, range(len(logits)), key=logits.__getitem__)
        return tuple(sorted(topk))

    def _encode_numpy(self, dense: Sequence[float]) -> tuple[int, ...]:
        dense_np = np.asarray(dense, dtype=np.float32)
        if self.config.sparse_input_threshold > 0.0:
            dense_np = dense_np.copy()
            dense_np[np.abs(dense_np) <= self.config.sparse_input_threshold] = 0.0

        norm = float(np.linalg.norm(dense_np))
        if norm > 0.0:
            dense_np = dense_np / norm

        logits = dense_np @ self.projection
        active_bits = self.config.active_bits
        topk = np.argpartition(logits, -active_bits)[-active_bits:]
        return tuple(int(index) for index in np.sort(topk))

    def _extract_sparse_values(self, dense: Sequence[float]) -> list[tuple[int, float]]:
        threshold = self.config.sparse_input_threshold
        sparse_values: list[tuple[int, float]] = []
        for index in range(self.config.input_dim):
            value = float(dense[index])
            if abs(value) <= threshold:
                continue
            sparse_values.append((index, value))

        if sparse_values:
            return sparse_values

        return [(index, float(dense[index])) for index in range(self.config.input_dim)]

    def _resolve_backend(self, requested: str) -> str:
        if requested == "numpy":
            if np is None:
                raise RuntimeError("Encoder backend 'numpy' requested but NumPy is not installed.")
            return "numpy"
        if requested == "python":
            return "python"
        if requested == "auto":
            return "numpy" if np is not None else "python"
        raise ValueError(f"Unsupported encoder backend: {requested}")
