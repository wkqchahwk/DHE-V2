from __future__ import annotations

from array import array
import math
import random

from ..core.config import ESNConfig

try:
    import numpy as np
except ImportError:  # pragma: no cover - fallback path remains available
    np = None


class WhiteMatterESN:
    def __init__(self, config: ESNConfig):
        self.config = config
        self.backend = self._resolve_backend(config.backend)
        rng = random.Random(config.seed)
        self.fan_in = max(1, min(config.recurrent_fan_in, config.reservoir_dim))

        input_scale = math.sqrt(config.input_dim)
        recurrent_scale = math.sqrt(self.fan_in)

        input_weights = [
            rng.uniform(-1.0, 1.0) / input_scale
            for _ in range(config.reservoir_dim * config.input_dim)
        ]
        recurrent_indices = []
        recurrent_weights = []
        for _row in range(config.reservoir_dim):
            sample = rng.sample(range(config.reservoir_dim), self.fan_in)
            sample.sort()
            for column in sample:
                recurrent_indices.append(column)
                recurrent_weights.append(
                    rng.uniform(-1.0, 1.0) * (config.spectral_scale / recurrent_scale)
                )

        if self.backend == "numpy":
            self.input_weights = np.asarray(input_weights, dtype=np.float32).reshape(
                config.reservoir_dim,
                config.input_dim,
            )
            self.recurrent_indices = np.asarray(recurrent_indices, dtype=np.int32).reshape(
                config.reservoir_dim,
                self.fan_in,
            )
            self.recurrent_weights = np.asarray(recurrent_weights, dtype=np.float32).reshape(
                config.reservoir_dim,
                self.fan_in,
            )
            self.state = np.zeros(config.reservoir_dim, dtype=np.float32)
            self.gain = np.ones(config.reservoir_dim, dtype=np.float32)
            self.bias = np.zeros(config.reservoir_dim, dtype=np.float32)
        else:
            self.input_weights = array("f", input_weights)
            self.recurrent_indices = array("I", recurrent_indices)
            self.recurrent_weights = array("f", recurrent_weights)
            self.state = array("f", [0.0]) * config.reservoir_dim
            self.gain = array("f", [1.0]) * config.reservoir_dim
            self.bias = array("f", [0.0]) * config.reservoir_dim

    def step(self, active_indices: tuple[int, ...]) -> float:
        if self.backend == "numpy":
            return self._step_numpy(active_indices)

        raw = [0.0] * self.config.reservoir_dim
        input_width = self.config.input_dim
        reservoir_dim = self.config.reservoir_dim
        fan_in = self.fan_in
        input_weights = self.input_weights
        recurrent_weights = self.recurrent_weights
        recurrent_indices = self.recurrent_indices
        state = self.state
        gain = self.gain
        bias = self.bias
        leak_rate = self.config.leak_rate

        for row in range(reservoir_dim):
            input_base = row * input_width
            input_term = 0.0
            for index in active_indices:
                input_term += input_weights[input_base + index]

            recurrent_term = 0.0
            recurrent_base = row * fan_in
            for offset in range(fan_in):
                column = recurrent_indices[recurrent_base + offset]
                recurrent_term += recurrent_weights[recurrent_base + offset] * state[column]
            raw[row] = input_term + recurrent_term

        activated = [
            math.tanh(gain[index] * raw[index] + bias[index])
            for index in range(reservoir_dim)
        ]

        next_state = array("f", [0.0]) * reservoir_dim
        norm_accumulator = 0.0
        for index in range(reservoir_dim):
            next_state[index] = (
                (1.0 - leak_rate) * state[index]
                + leak_rate * activated[index]
            )
            norm_accumulator += next_state[index] * next_state[index]
        self.state = next_state
        self._intrinsic_plasticity(self.state)
        return math.sqrt(norm_accumulator)

    def _step_numpy(self, active_indices: tuple[int, ...]) -> float:
        if active_indices:
            input_term = self.input_weights[:, list(active_indices)].sum(axis=1)
        else:
            input_term = np.zeros(self.config.reservoir_dim, dtype=np.float32)

        recurrent_term = (
            self.recurrent_weights * self.state[self.recurrent_indices]
        ).sum(axis=1)
        raw = input_term + recurrent_term
        activated = np.tanh(self.gain * raw + self.bias)
        self.state = ((1.0 - self.config.leak_rate) * self.state) + (self.config.leak_rate * activated)
        self._intrinsic_plasticity_numpy(self.state)
        return float(np.linalg.norm(self.state))

    def _intrinsic_plasticity(self, activation: array) -> None:
        for index, value in enumerate(activation):
            mean_error = value - self.config.target_mean
            self.bias[index] -= self.config.ip_bias_lr * mean_error
            self.gain[index] += self.config.ip_gain_lr * (1.0 - value * value - abs(mean_error))
            self.gain[index] = min(3.0, max(0.1, self.gain[index]))

    def _intrinsic_plasticity_numpy(self, activation) -> None:
        mean_error = activation - self.config.target_mean
        self.bias -= self.config.ip_bias_lr * mean_error
        self.gain += self.config.ip_gain_lr * (1.0 - activation * activation - np.abs(mean_error))
        np.clip(self.gain, 0.1, 3.0, out=self.gain)

    def replay(self, workspace_sequence: list[tuple[int, ...]], preserve_state: bool = True) -> float:
        if not workspace_sequence:
            return 0.0

        if self.backend == "numpy":
            original_state = self.state.copy() if preserve_state else None
        else:
            original_state = array("f", self.state) if preserve_state else None

        norms = [self.step(workspace_sdr) for workspace_sdr in workspace_sequence]

        if preserve_state and original_state is not None:
            self.state = original_state

        return float(sum(norms) / len(norms))

    def sleep_consolidate(self, workspace_sequence: list[tuple[int, ...]]) -> tuple[int, int]:
        if not workspace_sequence:
            return 0, 0
        if self.backend == "numpy":
            return self._sleep_consolidate_numpy(workspace_sequence)
        return self._sleep_consolidate_python(workspace_sequence)

    def _sleep_consolidate_numpy(self, workspace_sequence: list[tuple[int, ...]]) -> tuple[int, int]:
        touched = np.zeros_like(self.recurrent_weights, dtype=np.float32)
        for workspace_sdr in workspace_sequence:
            if not workspace_sdr:
                continue
            source_activity = np.abs(self.state[self.recurrent_indices])
            touched += source_activity
            touched[:, :] += self.config.sleep_rewire_scale * 0.0

        strengthen_mask = touched > np.mean(touched)
        self.recurrent_weights[strengthen_mask] *= (1.0 + self.config.sleep_strengthen_scale)
        pruned_mask = np.abs(self.recurrent_weights) < self.config.sleep_prune_threshold
        pruned = int(np.count_nonzero(pruned_mask))
        self.recurrent_weights[pruned_mask] = np.sign(self.recurrent_weights[pruned_mask]) * self.config.sleep_rewire_scale
        strengthened = int(np.count_nonzero(strengthen_mask))
        return pruned, strengthened

    def _sleep_consolidate_python(self, workspace_sequence: list[tuple[int, ...]]) -> tuple[int, int]:
        fan_in = self.fan_in
        reservoir_dim = self.config.reservoir_dim
        touched = [0.0] * len(self.recurrent_weights)
        for _workspace_sdr in workspace_sequence:
            for row in range(reservoir_dim):
                base = row * fan_in
                for offset in range(fan_in):
                    touched[base + offset] += abs(self.state[self.recurrent_indices[base + offset]])

        mean_touch = sum(touched) / len(touched) if touched else 0.0
        pruned = 0
        strengthened = 0
        for index, score in enumerate(touched):
            if score > mean_touch:
                self.recurrent_weights[index] *= (1.0 + self.config.sleep_strengthen_scale)
                strengthened += 1
            if abs(self.recurrent_weights[index]) < self.config.sleep_prune_threshold:
                sign = -1.0 if self.recurrent_weights[index] < 0 else 1.0
                self.recurrent_weights[index] = sign * self.config.sleep_rewire_scale
                pruned += 1
        return pruned, strengthened

    def _resolve_backend(self, requested: str) -> str:
        if requested == "numpy":
            if np is None:
                raise RuntimeError("ESN backend 'numpy' requested but NumPy is not installed.")
            return "numpy"
        if requested == "python":
            return "python"
        if requested == "auto":
            return "numpy" if np is not None else "python"
        raise ValueError(f"Unsupported ESN backend: {requested}")
