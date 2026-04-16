from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq

from ..core.config import ClusterConfig
from ..core.types import RegionTelemetry


def overlap_ratio(left: tuple[int, ...] | None, right: tuple[int, ...] | None) -> float:
    if not left or not right:
        return 0.0
    overlap = _sorted_overlap_count(left, right)
    denom = max(len(left), len(right))
    return float(overlap / denom)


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


class LocalHTMCluster:
    """A compact Temporal Memory style cluster with cells, segments and winner cells."""

    def __init__(self, config: ClusterConfig):
        self.config = config
        self.prev_sdr: tuple[int, ...] | None = None
        self.recent_surprise = 0.0
        self.active_cells: set[int] = set()
        self.winner_cells: set[int] = set()
        self.predictive_cells: set[int] = set()
        self.predicted_columns: tuple[int, ...] = ()
        self._active_segment_by_cell: dict[int, int] = {}
        self._matching_segment_by_cell: dict[int, int] = {}
        self._segments_by_cell: dict[int, list[dict[int, float]]] = defaultdict(list)
        self._segment_usage: Counter[int] = Counter()
        self._segment_key_to_id: dict[tuple[int, int], int] = {}
        self._next_segment_id = 0

    def predict(self) -> tuple[int, ...]:
        return self.predicted_columns

    def evaluate(
        self,
        current_sdr: tuple[int, ...],
        predicted: tuple[int, ...] | None = None,
        update_trace: bool = True,
    ) -> tuple[tuple[int, ...], float, float]:
        predicted = predicted if predicted is not None else self.predict()
        overlap = overlap_ratio(predicted, current_sdr)
        surprise = 1.0 - overlap
        novelty = 1.0 - overlap_ratio(self.prev_sdr, current_sdr) if self.prev_sdr is not None else 1.0
        if update_trace:
            self.recent_surprise = 0.8 * self.recent_surprise + 0.2 * surprise
        return predicted, surprise, novelty

    def commit(self, current_sdr: tuple[int, ...]) -> None:
        active_columns = tuple(sorted(int(bit) for bit in current_sdr))
        active_cells: set[int] = set()
        winner_cells: set[int] = set()

        for column in active_columns:
            predictive_cells = self._predictive_cells_for_column(column)
            if predictive_cells:
                active_cells.update(predictive_cells)
                winner_cell = self._best_predictive_cell(predictive_cells)
                winner_cells.add(winner_cell)
                self._learn_on_cell(winner_cell, self.winner_cells)
            else:
                burst_cells = self._cells_for_column(column)
                active_cells.update(burst_cells)
                winner_cell = self._best_matching_cell(column, self.winner_cells)
                winner_cells.add(winner_cell)
                self._learn_on_cell(winner_cell, self.winner_cells)

        self._punish_incorrect_predictions(active_columns)
        self.active_cells = active_cells
        self.winner_cells = winner_cells
        self.prev_sdr = active_columns
        self._activate_dendrites(self.active_cells)

    def reinforce_transition(
        self,
        prev_sdr: tuple[int, ...],
        current_sdr: tuple[int, ...],
        weight: float = 1.0,
        decay_existing: bool = False,
    ) -> None:
        if not prev_sdr or not current_sdr:
            return
        source_cells = {self._cell_id(column, 0) for column in prev_sdr}
        for column in current_sdr:
            target_cell = self._cell_id(int(column), 0)
            self._learn_on_specific_cell(target_cell, source_cells, weight)
        if decay_existing:
            self._decay_all_segments()
        self.prev_sdr = tuple(sorted(int(bit) for bit in current_sdr))
        self.active_cells = {self._cell_id(column, 0) for column in current_sdr}
        self.winner_cells = set(self.active_cells)
        self._activate_dendrites(self.active_cells)

    def transition_mass(self) -> float:
        total = 0.0
        for segments in self._segments_by_cell.values():
            for segment in segments:
                total += sum(segment.values())
        return total

    def sleep_consolidate(self) -> tuple[int, int]:
        pruned = 0
        strengthened = 0
        for cell, segments in list(self._segments_by_cell.items()):
            if not segments:
                continue
            scored_segments = [
                (sum(segment.values()), index)
                for index, segment in enumerate(segments)
            ]
            top_indices = {
                index
                for _, index in heapq.nlargest(
                    self.config.sleep_max_transitions_per_bit,
                    scored_segments,
                )
            }
            kept_segments = []
            for index, segment in enumerate(segments):
                if index not in top_indices:
                    pruned += 1
                    continue
                for source_cell in list(segment.keys()):
                    segment[source_cell] *= self.config.permanence_decay
                    if segment[source_cell] < self.config.sleep_prune_threshold:
                        del segment[source_cell]
                        pruned += 1
                if segment:
                    best_source = max(segment, key=segment.__getitem__)
                    segment[best_source] = min(1.0, segment[best_source] + 0.05)
                    kept_segments.append(segment)
                    strengthened += 1
                else:
                    pruned += 1
            if kept_segments:
                self._segments_by_cell[cell] = kept_segments[: self.config.max_segments_per_cell]
            else:
                del self._segments_by_cell[cell]
        self._refresh_prediction_cache()
        return pruned, strengthened

    def _activate_dendrites(self, source_cells: set[int]) -> None:
        predictive_cells: set[int] = set()
        active_segment_by_cell: dict[int, int] = {}
        matching_segment_by_cell: dict[int, int] = {}
        predicted_columns: set[int] = set()

        for cell, segments in self._segments_by_cell.items():
            best_active_index = -1
            best_active_score = -1
            best_matching_index = -1
            best_matching_score = -1
            for index, segment in enumerate(segments):
                connected_score = self._connected_overlap(segment, source_cells)
                potential_score = self._potential_overlap(segment, source_cells)
                if connected_score > best_active_score:
                    best_active_score = connected_score
                    best_active_index = index
                if potential_score > best_matching_score:
                    best_matching_score = potential_score
                    best_matching_index = index
            if best_matching_score >= self.config.min_threshold:
                matching_segment_by_cell[cell] = best_matching_index
            if best_active_score >= self.config.activation_threshold:
                predictive_cells.add(cell)
                active_segment_by_cell[cell] = best_active_index
                predicted_columns.add(self._column_for_cell(cell))

        self.predictive_cells = predictive_cells
        self.predicted_columns = tuple(sorted(predicted_columns))[: self.config.prediction_top_k]
        self._active_segment_by_cell = active_segment_by_cell
        self._matching_segment_by_cell = matching_segment_by_cell

    def _predictive_cells_for_column(self, column: int) -> list[int]:
        start = column * self.config.cells_per_column
        end = start + self.config.cells_per_column
        return [cell for cell in self.predictive_cells if start <= cell < end]

    def _best_predictive_cell(self, cells: list[int]) -> int:
        return max(
            cells,
            key=lambda cell: self._connected_overlap(
                self._segment_for_cell(cell, self._active_segment_by_cell.get(cell, -1)),
                self.active_cells,
            ),
        )

    def _best_matching_cell(self, column: int, source_cells: set[int]) -> int:
        best_cell = self._cell_id(column, 0)
        best_score = -1
        best_segments = 10**9
        for cell in self._cells_for_column(column):
            segment_index = self._matching_segment_by_cell.get(cell, -1)
            score = self._potential_overlap(self._segment_for_cell(cell, segment_index), source_cells)
            segment_count = len(self._segments_by_cell.get(cell, ()))
            if score > best_score or (score == best_score and segment_count < best_segments):
                best_score = score
                best_segments = segment_count
                best_cell = cell
        return best_cell

    def _learn_on_cell(self, cell: int, source_cells: set[int]) -> None:
        segment_index = self._active_segment_by_cell.get(cell)
        if segment_index is None:
            segment_index = self._matching_segment_by_cell.get(cell, -1)
        self._learn_on_specific_cell(cell, source_cells, 1.0, segment_index)

    def _learn_on_specific_cell(
        self,
        cell: int,
        source_cells: set[int],
        weight: float,
        segment_index: int | None = None,
    ) -> None:
        if segment_index is None:
            segment_index = -1
        segments = self._segments_by_cell[cell]
        if segment_index < 0 or segment_index >= len(segments):
            if len(segments) >= self.config.max_segments_per_cell:
                segment_index = min(
                    range(len(segments)),
                    key=lambda index: self._segment_usage[self._segment_id(cell, index)],
                )
            else:
                segments.append({})
                segment_index = len(segments) - 1
        segment = segments[segment_index]
        inc = self.config.permanence_increment * weight * self.config.learning_rate
        dec = self.config.permanence_decrement * weight * self.config.learning_rate
        for source_cell in list(segment.keys()):
            if source_cell in source_cells:
                segment[source_cell] = min(1.0, segment[source_cell] + inc)
            else:
                segment[source_cell] = max(0.0, segment[source_cell] - dec)
                if segment[source_cell] <= 0.0:
                    del segment[source_cell]
        for source_cell in sorted(source_cells):
            if len(segment) >= self.config.max_synapses_per_segment:
                break
            if source_cell not in segment:
                segment[source_cell] = self.config.initial_permanence
        self._segment_usage[self._segment_id(cell, segment_index)] += 1

    def _punish_incorrect_predictions(self, active_columns: tuple[int, ...]) -> None:
        active_set = set(active_columns)
        for cell in tuple(self.predictive_cells):
            column = self._column_for_cell(cell)
            if column in active_set:
                continue
            segment_index = self._active_segment_by_cell.get(cell, -1)
            segment = self._segment_for_cell(cell, segment_index)
            if not segment:
                continue
            for source_cell in list(segment.keys()):
                if source_cell in self.active_cells:
                    segment[source_cell] = max(
                        0.0,
                        segment[source_cell] - self.config.predicted_segment_decrement,
                    )
                    if segment[source_cell] <= 0.0:
                        del segment[source_cell]

    def _decay_all_segments(self) -> None:
        for segments in self._segments_by_cell.values():
            for segment in segments:
                for source_cell in list(segment.keys()):
                    segment[source_cell] *= self.config.permanence_decay
                    if segment[source_cell] < self.config.sleep_prune_threshold:
                        del segment[source_cell]

    def _refresh_prediction_cache(self) -> None:
        self._activate_dendrites(self.active_cells)

    def _segment_for_cell(self, cell: int, segment_index: int) -> dict[int, float]:
        segments = self._segments_by_cell.get(cell)
        if not segments or segment_index < 0 or segment_index >= len(segments):
            return {}
        return segments[segment_index]

    def _connected_overlap(self, segment: dict[int, float], source_cells: set[int]) -> int:
        if not segment or not source_cells:
            return 0
        return sum(
            1
            for source_cell, permanence in segment.items()
            if permanence >= self.config.connected_permanence and source_cell in source_cells
        )

    def _potential_overlap(self, segment: dict[int, float], source_cells: set[int]) -> int:
        if not segment or not source_cells:
            return 0
        return sum(1 for source_cell in segment if source_cell in source_cells)

    def _cells_for_column(self, column: int) -> tuple[int, ...]:
        start = column * self.config.cells_per_column
        return tuple(start + offset for offset in range(self.config.cells_per_column))

    def _cell_id(self, column: int, cell_index: int) -> int:
        return int(column) * self.config.cells_per_column + cell_index

    def _column_for_cell(self, cell: int) -> int:
        return int(cell) // self.config.cells_per_column

    def _segment_id(self, cell: int, segment_index: int) -> int:
        key = (int(cell), int(segment_index))
        segment_id = self._segment_key_to_id.get(key)
        if segment_id is None:
            segment_id = self._next_segment_id
            self._next_segment_id += 1
            self._segment_key_to_id[key] = segment_id
        return segment_id


class HTMControlRegion:
    """A control region backed by multiple TM-style clusters."""

    def __init__(
        self,
        region_name: str,
        cluster_count: int,
        prediction_top_k: int,
        surprise_threshold: float,
    ) -> None:
        self.region_name = region_name
        self.cluster_count = max(1, cluster_count)
        self.surprise_threshold = surprise_threshold
        self._salt = int.from_bytes(
            hashlib.blake2b(region_name.encode("utf-8"), digest_size=2).digest(),
            "little",
        )
        self.clusters = [
            LocalHTMCluster(
                ClusterConfig(
                    cluster_id=index,
                    prediction_top_k=prediction_top_k,
                )
            )
            for index in range(self.cluster_count)
        ]

    def observe(self, sdr: tuple[int, ...], commit: bool = True) -> RegionTelemetry:
        routed = self._route_sdr(sdr)
        predicted_union: set[int] = set()
        active_union: set[int] = set()
        active_cluster_ids = []
        surprises = []
        burst_count = 0
        confidences = []

        for cluster in self.clusters:
            current_sdr = routed[cluster.config.cluster_id]
            predicted = cluster.predict()
            predicted, surprise, _ = cluster.evaluate(
                current_sdr,
                predicted,
                update_trace=commit,
            )
            if current_sdr:
                active_cluster_ids.append(cluster.config.cluster_id)
                active_union.update(current_sdr)
            if predicted:
                predicted_union.update(predicted)
            if current_sdr or predicted:
                surprises.append(surprise)
                confidences.append(1.0 - surprise)
                if surprise >= self.surprise_threshold:
                    burst_count += 1
            if commit and current_sdr:
                cluster.commit(current_sdr)

        active_tuple = tuple(sorted(active_union))
        predicted_tuple = tuple(sorted(predicted_union))
        mean_surprise = float(sum(surprises) / len(surprises)) if surprises else 1.0
        confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0
        burst_rate = float(burst_count / len(surprises)) if surprises else 1.0
        return RegionTelemetry(
            region_name=self.region_name,
            active_sdr=active_tuple,
            predicted_sdr=predicted_tuple,
            prediction_confidence=confidence,
            mean_surprise=mean_surprise,
            burst_rate=burst_rate,
            active_cluster_ids=tuple(active_cluster_ids),
        )

    def _route_sdr(self, sdr: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        buckets: list[list[int]] = [[] for _ in range(self.cluster_count)]
        for bit in sdr:
            bucket = (int(bit) + self._salt) % self.cluster_count
            buckets[bucket].append(int(bit))
        return tuple(tuple(bucket) for bucket in buckets)
