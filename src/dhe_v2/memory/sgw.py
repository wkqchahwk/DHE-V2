from __future__ import annotations

from collections import deque
import heapq

from ..core.config import SGWConfig
from ..core.types import ClusterSignal


class SparseGlobalWorkspace:
    def __init__(self, config: SGWConfig):
        self.config = config
        self.history: deque[tuple[int, ...]] = deque(maxlen=config.history_size)
        self.last_selected: set[int] = set()
        self.gate_floor = config.gate_floor

    def _historical_novelty(self, sdr: tuple[int, ...]) -> float:
        if not self.history:
            return 1.0
        scores = []
        for prior in self.history:
            overlap = _sorted_overlap_count(sdr, prior)
            union = len(sdr) + len(prior) - overlap
            if union == 0:
                scores.append(1.0)
            else:
                scores.append(1.0 - (overlap / union))
        return float(sum(scores) / len(scores))

    def gate(self, signals: list[ClusterSignal]) -> tuple[int, ...]:
        if not signals:
            return ()

        novelty_cache: dict[tuple[int, ...], float] = {}
        for signal in signals:
            persistence = 1.0 if signal.cluster_id in self.last_selected else signal.persistence
            novelty = novelty_cache.get(signal.sdr)
            if novelty is None:
                novelty = self._historical_novelty(signal.sdr)
                novelty_cache[signal.sdr] = novelty
            signal.priority = (
                self.config.surprise_weight * signal.surprise
                + self.config.novelty_weight * novelty
                + self.config.persistence_weight * persistence
            )

        ranked = heapq.nlargest(
            self.config.broadcast_slots,
            signals,
            key=lambda item: item.priority,
        )
        selected = [item for item in ranked if item.priority >= self.gate_floor]
        if not selected and ranked:
            selected = [ranked[0]]
        self.last_selected = {item.cluster_id for item in selected}

        if not selected:
            return ()

        merged = tuple(sorted({bit for item in selected for bit in item.sdr}))
        self.history.append(merged)
        return merged

    def sleep_consolidate(self) -> float:
        if not self.history:
            return self.gate_floor

        mean_activity = sum(len(item) for item in self.history) / len(self.history)
        target_floor = 0.0 if mean_activity <= 0 else min(1.0, mean_activity / max(1, max(len(item) for item in self.history)))
        self.gate_floor = ((1.0 - self.config.sleep_floor_lr) * self.gate_floor) + (
            self.config.sleep_floor_lr * (0.25 * target_floor)
        )
        return self.gate_floor


def _sorted_overlap_count(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    left_index = 0
    right_index = 0
    overlap = 0
    while left_index < len(left) and right_index < len(right):
        left_value = left[left_index]
        right_value = right[right_index]
        if left_value == right_value:
            overlap += 1
            left_index += 1
            right_index += 1
        elif left_value < right_value:
            left_index += 1
        else:
            right_index += 1
    return overlap
