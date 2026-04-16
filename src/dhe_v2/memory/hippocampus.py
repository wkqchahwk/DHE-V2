from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import heapq

from ..core.config import HippocampusConfig
from ..core.types import CompletionResult, HippocampalPressure, ReplayEvent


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


def _overlap_ratio(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    if not left or not right:
        return 0.0
    overlap = _sorted_overlap_count(left, right)
    denom = max(len(left), len(right))
    return float(overlap / denom)


@dataclass(slots=True)
class CloneState:
    clone_id: int
    anchor: tuple[int, ...]
    visits: int = 0
    bit_counts: Counter[int] = field(default_factory=Counter)
    workspace_counts: Counter[int] = field(default_factory=Counter)
    predecessor_counts: Counter[int] = field(default_factory=Counter)
    last_tick: int = -1
    _prototype_cache: tuple[int, ...] = ()
    _workspace_cache: tuple[int, ...] = ()
    _prototype_cache_limit: int = 0
    _workspace_cache_limit: int = 0

    def prototype(self, limit: int) -> tuple[int, ...]:
        if limit <= 0:
            return ()
        if self._prototype_cache_limit >= limit and self._prototype_cache:
            return self._prototype_cache[:limit]
        top_bits = heapq.nlargest(limit, self.bit_counts, key=self.bit_counts.__getitem__)
        self._prototype_cache = tuple(sorted(top_bits))
        self._prototype_cache_limit = limit
        return self._prototype_cache

    def workspace_prototype(self, limit: int) -> tuple[int, ...]:
        if limit <= 0:
            return ()
        if self._workspace_cache_limit >= limit and self._workspace_cache:
            return self._workspace_cache[:limit]
        top_bits = heapq.nlargest(limit, self.workspace_counts, key=self.workspace_counts.__getitem__)
        self._workspace_cache = tuple(sorted(top_bits))
        self._workspace_cache_limit = limit
        return self._workspace_cache

    def invalidate_cache(self) -> None:
        self._prototype_cache = ()
        self._workspace_cache = ()
        self._prototype_cache_limit = 0
        self._workspace_cache_limit = 0


@dataclass(slots=True)
class LongTermPattern:
    pattern_id: int
    source_clone_id: int
    support: int = 0
    bit_counts: Counter[int] = field(default_factory=Counter)
    _prototype_cache: tuple[int, ...] = ()
    _prototype_cache_limit: int = 0

    def prototype(self, limit: int) -> tuple[int, ...]:
        if limit <= 0:
            return ()
        if self._prototype_cache_limit >= limit and self._prototype_cache:
            return self._prototype_cache[:limit]
        top_bits = heapq.nlargest(limit, self.bit_counts, key=self.bit_counts.__getitem__)
        self._prototype_cache = tuple(sorted(top_bits))
        self._prototype_cache_limit = limit
        return self._prototype_cache

    def invalidate_cache(self) -> None:
        self._prototype_cache = ()
        self._prototype_cache_limit = 0


@dataclass(slots=True)
class CloneSelectionResult:
    clone_id: int | None
    best_score: float
    created_new_clone: bool
    anchor_collision: bool
    anchor_saturated: bool
    forced_reuse: bool


@dataclass(slots=True)
class SeparationPressureEvent:
    created_new_clone: bool
    anchor_collision: bool
    anchor_saturated: bool
    forced_reuse: bool


class HippocampusBuffer:
    def __init__(self, config: HippocampusConfig):
        self.config = config
        self.buffer: deque[ReplayEvent] = deque(maxlen=config.capacity)
        self.prev_clone_id: int | None = None
        self.next_event_id = 0
        self.next_clone_id = 0
        self.next_pattern_id = 0
        self.anchor_to_clones: dict[tuple[int, ...], list[int]] = defaultdict(list)
        self.clones: dict[int, CloneState] = {}
        self.long_term_patterns: dict[int, LongTermPattern] = {}
        self.event_lookup: dict[int, ReplayEvent] = {}
        self.clone_to_event_ids: dict[int, deque[int]] = defaultdict(deque)
        self.input_anchor_to_event_ids: dict[tuple[int, ...], deque[int]] = defaultdict(deque)
        self.workspace_anchor_to_event_ids: dict[tuple[int, ...], deque[int]] = defaultdict(deque)
        self.input_bit_to_event_ids: dict[int, deque[int]] = defaultdict(deque)
        self.workspace_bit_to_event_ids: dict[int, deque[int]] = defaultdict(deque)
        self.recent_separation_events: deque[SeparationPressureEvent] = deque(maxlen=config.pressure_window)

    def complete_pattern(
        self,
        cue_sdr: tuple[int, ...],
        workspace_sdr: tuple[int, ...],
        cluster_predictions: dict[int, tuple[int, ...]],
        target_bits: int,
    ) -> CompletionResult:
        matched_clone = self._select_clone(
            cue_sdr=cue_sdr,
            workspace_sdr=workspace_sdr,
            create_if_missing=False,
        ).clone_id

        votes: Counter[int] = Counter()
        source_ticks: list[int] = []
        recalled_patterns: list[int] = []

        for bit in cue_sdr:
            votes[int(bit)] += self.config.completion_cue_weight

        if matched_clone is not None:
            clone_state = self.clones[matched_clone]
            for bit in clone_state.prototype(target_bits):
                votes[int(bit)] += self.config.completion_clone_weight

        candidate_events = self._top_candidate_events(cue_sdr, workspace_sdr, matched_clone)
        for score, event in candidate_events[: self.config.completion_candidates]:
            if score <= 0.0:
                continue
            source_ticks.append(event.tick)
            for bit in event.input_sdr:
                votes[int(bit)] += self.config.completion_event_weight * score
            for bit in event.workspace_sdr:
                votes[int(bit)] += 0.5 * self.config.completion_event_weight * score

        for predicted_sdr in cluster_predictions.values():
            for bit in predicted_sdr:
                votes[int(bit)] += self.config.completion_cluster_weight

        for pattern in self._matching_long_term_patterns(cue_sdr, matched_clone):
            recalled_patterns.append(pattern.pattern_id)
            for bit in pattern.prototype(target_bits):
                votes[int(bit)] += self.config.completion_pattern_weight

        if not votes:
            return CompletionResult(
                completed_sdr=cue_sdr,
                matched_clone_id=matched_clone,
                recalled_pattern_ids=tuple(),
                source_event_ticks=tuple(),
            )

        top_bits = heapq.nlargest(target_bits, votes, key=lambda bit: (votes[bit], -bit))
        completed = tuple(sorted(top_bits))
        return CompletionResult(
            completed_sdr=completed,
            matched_clone_id=matched_clone,
            recalled_pattern_ids=tuple(recalled_patterns),
            source_event_ticks=tuple(source_ticks),
        )

    def store(
        self,
        event: ReplayEvent,
        cluster_predictions: dict[int, tuple[int, ...]] | None = None,
    ) -> None:
        if len(self.buffer) == self.buffer.maxlen and self.buffer:
            evicted = self.buffer[0]
            self._evict_event(evicted)

        selection = self._select_clone(
            cue_sdr=event.input_sdr,
            workspace_sdr=event.workspace_sdr,
            create_if_missing=True,
        )
        clone_id = selection.clone_id
        event.event_id = self.next_event_id
        self.next_event_id += 1
        event.clone_id = clone_id
        self.buffer.append(event)
        self.event_lookup[event.event_id] = event
        if clone_id is not None:
            self.clone_to_event_ids[clone_id].append(event.event_id)
        self.input_anchor_to_event_ids[self._input_anchor(event.input_sdr)].append(event.event_id)
        self.workspace_anchor_to_event_ids[self._workspace_anchor(event.workspace_sdr)].append(event.event_id)
        for bit in event.input_sdr[: self.config.input_posting_bits]:
            self.input_bit_to_event_ids[int(bit)].append(event.event_id)
        for bit in event.workspace_sdr[: self.config.workspace_posting_bits]:
            self.workspace_bit_to_event_ids[int(bit)].append(event.event_id)
        self._update_clone(clone_id, event)
        self._update_long_term_pattern(clone_id, event, cluster_predictions or {})
        self._record_separation_event(selection)
        self.prev_clone_id = clone_id

    def sample_recent_sequence(self) -> list[ReplayEvent]:
        if not self.buffer:
            return []
        return list(self.buffer)[-self.config.replay_length :]

    def replay_statistics(self) -> dict[str, float]:
        if not self.buffer:
            return {"events": 0.0, "mean_surprise": 0.0}
        surprises = [event.surprise_mean for event in self.buffer]
        return {
            "events": float(len(self.buffer)),
            "mean_surprise": float(sum(surprises) / len(surprises)),
        }

    def reset_separation_pressure(self) -> None:
        self.recent_separation_events.clear()

    def separation_pressure(self) -> HippocampalPressure:
        clone_counts = [len(clone_ids) for clone_ids in self.anchor_to_clones.values()]
        max_clones = max(1, self.config.max_clones_per_anchor)
        clone_load_mean = (
            float(sum(clone_counts) / (len(clone_counts) * max_clones))
            if clone_counts
            else 0.0
        )
        clone_load_peak = (
            float(max(clone_counts) / max_clones)
            if clone_counts
            else 0.0
        )
        recent_count = len(self.recent_separation_events)
        if recent_count:
            clone_creation_rate = (
                sum(1 for event in self.recent_separation_events if event.created_new_clone) / recent_count
            )
            collision_rate = (
                sum(1 for event in self.recent_separation_events if event.anchor_collision) / recent_count
            )
            saturation_rate = (
                sum(1 for event in self.recent_separation_events if event.anchor_saturated) / recent_count
            )
            forced_reuse_rate = (
                sum(1 for event in self.recent_separation_events if event.forced_reuse) / recent_count
            )
        else:
            clone_creation_rate = 0.0
            collision_rate = 0.0
            saturation_rate = 0.0
            forced_reuse_rate = 0.0

        weighted_components = {
            "clone_load": clone_load_mean * self.config.pressure_clone_load_weight,
            "clone_creation": clone_creation_rate * self.config.pressure_creation_weight,
            "anchor_collision": collision_rate * self.config.pressure_collision_weight,
            "anchor_saturation": saturation_rate * self.config.pressure_saturation_weight,
            "forced_reuse": forced_reuse_rate * self.config.pressure_forced_reuse_weight,
        }
        pressure_score = float(sum(weighted_components.values()))
        dominant_signal = max(weighted_components, key=weighted_components.get) if weighted_components else "none"
        should_request_sleep = pressure_score >= self.config.sleep_request_threshold
        separation_exhausted = bool(
            clone_load_peak >= 1.0
            and saturation_rate > 0.0
            and forced_reuse_rate > 0.0
        )
        return HippocampalPressure(
            pressure_score=pressure_score,
            clone_load_mean=clone_load_mean,
            clone_load_peak=clone_load_peak,
            clone_creation_rate=clone_creation_rate,
            collision_rate=collision_rate,
            saturation_rate=saturation_rate,
            forced_reuse_rate=forced_reuse_rate,
            should_request_sleep=should_request_sleep,
            separation_exhausted=separation_exhausted,
            dominant_signal=dominant_signal,
        )

    def sample_sleep_sequences(self) -> list[list[ReplayEvent]]:
        if len(self.buffer) < 2:
            return []

        sequences: list[list[ReplayEvent]] = []
        recent = self.sample_recent_sequence()
        if len(recent) >= 2:
            sequences.append(recent)

        clone_rank = sorted(
            self.clones.values(),
            key=lambda clone: (clone.visits, clone.last_tick),
            reverse=True,
        )
        for clone in clone_rank[: self.config.sleep_sequence_count]:
            event_ids = list(self.clone_to_event_ids.get(clone.clone_id, ()))
            if len(event_ids) < 2:
                continue
            events = [
                self.event_lookup[event_id]
                for event_id in event_ids[-self.config.replay_length :]
                if event_id in self.event_lookup
            ]
            if len(events) >= 2:
                sequences.append(events)

        deduplicated: list[list[ReplayEvent]] = []
        seen_signatures: set[tuple[int, ...]] = set()
        for sequence in sequences:
            signature = tuple(event.event_id for event in sequence)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            deduplicated.append(sequence)
        return deduplicated

    def sample_sleep_patterns(self, target_bits: int) -> list[tuple[int, ...]]:
        patterns = sorted(
            self.long_term_patterns.values(),
            key=lambda pattern: pattern.support,
            reverse=True,
        )
        return [
            pattern.prototype(target_bits)
            for pattern in patterns[: self.config.sleep_pattern_count]
            if pattern.prototype(target_bits)
        ]

    def sleep_consolidate(self) -> tuple[int, int]:
        pruned_clones = 0
        pruned_patterns = 0

        for clone_id, clone in list(self.clones.items()):
            if clone.visits > self.config.clone_prune_visits:
                continue
            if self.clone_to_event_ids.get(clone_id):
                continue
            anchor = clone.anchor
            if anchor in self.anchor_to_clones:
                self.anchor_to_clones[anchor] = [item for item in self.anchor_to_clones[anchor] if item != clone_id]
                if not self.anchor_to_clones[anchor]:
                    del self.anchor_to_clones[anchor]
            del self.clones[clone_id]
            self.clone_to_event_ids.pop(clone_id, None)
            pruned_clones += 1

        for clone_id, pattern in list(self.long_term_patterns.items()):
            if pattern.support > self.config.pattern_prune_support:
                continue
            del self.long_term_patterns[clone_id]
            pruned_patterns += 1

        return pruned_clones, pruned_patterns

    def _select_clone(
        self,
        cue_sdr: tuple[int, ...],
        workspace_sdr: tuple[int, ...],
        create_if_missing: bool,
    ) -> CloneSelectionResult:
        anchor = cue_sdr[: self.config.observation_anchor_bits]
        clone_ids = list(self.anchor_to_clones.get(anchor, []))
        anchor_collision = len(clone_ids) > 1
        anchor_saturated = len(clone_ids) >= self.config.max_clones_per_anchor
        if not clone_ids and not create_if_missing:
            clone_ids = list(self.clones.keys())
        best_id: int | None = None
        best_score = -1.0

        for clone_id in clone_ids:
            clone = self.clones[clone_id]
            score = self._clone_match_score(clone, cue_sdr, workspace_sdr)
            if score > best_score:
                best_score = score
                best_id = clone_id

        if create_if_missing and best_id is None:
            for clone_id, clone in self.clones.items():
                if clone_id in clone_ids:
                    continue
                score = self._clone_match_score(clone, cue_sdr, workspace_sdr)
                if score > best_score:
                    best_score = score
                    best_id = clone_id

        if best_id is not None and best_score >= self.config.separation_threshold:
            return CloneSelectionResult(
                clone_id=best_id,
                best_score=best_score,
                created_new_clone=False,
                anchor_collision=anchor_collision,
                anchor_saturated=anchor_saturated,
                forced_reuse=False,
            )

        if not create_if_missing:
            return CloneSelectionResult(
                clone_id=None,
                best_score=best_score,
                created_new_clone=False,
                anchor_collision=anchor_collision,
                anchor_saturated=anchor_saturated,
                forced_reuse=False,
            )

        if len(clone_ids) < self.config.max_clones_per_anchor:
            clone_id = self.next_clone_id
            self.next_clone_id += 1
            self.clones[clone_id] = CloneState(clone_id=clone_id, anchor=anchor)
            self.anchor_to_clones[anchor].append(clone_id)
            return CloneSelectionResult(
                clone_id=clone_id,
                best_score=best_score,
                created_new_clone=True,
                anchor_collision=anchor_collision,
                anchor_saturated=anchor_saturated,
                forced_reuse=False,
            )

        return CloneSelectionResult(
            clone_id=best_id,
            best_score=best_score,
            created_new_clone=False,
            anchor_collision=anchor_collision,
            anchor_saturated=True,
            forced_reuse=True,
        )

    def _clone_match_score(
        self,
        clone: CloneState,
        cue_sdr: tuple[int, ...],
        workspace_sdr: tuple[int, ...],
    ) -> float:
        input_score = _overlap_ratio(clone.prototype(len(cue_sdr) or 1), cue_sdr)
        context_score = _overlap_ratio(clone.workspace_prototype(len(workspace_sdr) or 1), workspace_sdr)
        transition_score = 0.0
        if self.prev_clone_id is not None and clone.visits > 0:
            transition_score = clone.predecessor_counts[self.prev_clone_id] / max(1, clone.visits)
        return (
            self.config.separation_input_weight * input_score
            + self.config.separation_context_weight * context_score
            + self.config.separation_transition_weight * transition_score
        )

    def _update_clone(self, clone_id: int | None, event: ReplayEvent) -> None:
        if clone_id is None:
            return
        clone = self.clones[clone_id]
        clone.visits += 1
        clone.last_tick = event.tick
        for bit in event.input_sdr:
            clone.bit_counts[int(bit)] += 1
        for bit in event.workspace_sdr:
            clone.workspace_counts[int(bit)] += 1
        if self.prev_clone_id is not None:
            clone.predecessor_counts[self.prev_clone_id] += 1
        clone.invalidate_cache()

    def _record_separation_event(self, selection: CloneSelectionResult) -> None:
        self.recent_separation_events.append(
            SeparationPressureEvent(
                created_new_clone=selection.created_new_clone,
                anchor_collision=selection.anchor_collision,
                anchor_saturated=selection.anchor_saturated,
                forced_reuse=selection.forced_reuse,
            )
        )

    def _top_candidate_events(
        self,
        cue_sdr: tuple[int, ...],
        workspace_sdr: tuple[int, ...],
        matched_clone_id: int | None,
    ) -> list[tuple[float, ReplayEvent]]:
        if not self.event_lookup:
            return []
        candidate_ids = self._candidate_event_ids(cue_sdr, workspace_sdr, matched_clone_id)
        if not candidate_ids:
            return []

        scored = []
        for event_id in candidate_ids:
            event = self.event_lookup.get(event_id)
            if event is None:
                continue
            score = _overlap_ratio(cue_sdr, event.input_sdr)
            score += 0.5 * _overlap_ratio(workspace_sdr, event.workspace_sdr)
            if matched_clone_id is not None and event.clone_id == matched_clone_id:
                score += 0.75
            scored.append((score, event))
        return heapq.nlargest(
            self.config.completion_candidates,
            scored,
            key=lambda item: item[0],
        )

    def _candidate_event_ids(
        self,
        cue_sdr: tuple[int, ...],
        workspace_sdr: tuple[int, ...],
        matched_clone_id: int | None,
    ) -> list[int]:
        candidate_ids: list[int] = []
        seen: set[int] = set()
        bit_votes: Counter[int] = Counter()

        if matched_clone_id is not None:
            self._extend_candidate_ids(
                candidate_ids,
                seen,
                self.clone_to_event_ids.get(matched_clone_id),
            )

        self._extend_candidate_ids(
            candidate_ids,
            seen,
            self.input_anchor_to_event_ids.get(self._input_anchor(cue_sdr)),
        )
        self._extend_candidate_ids(
            candidate_ids,
            seen,
            self.workspace_anchor_to_event_ids.get(self._workspace_anchor(workspace_sdr)),
        )
        self._collect_posting_votes(
            bit_votes,
            cue_sdr[: self.config.input_posting_bits],
            self.input_bit_to_event_ids,
            weight=2.0,
        )
        self._collect_posting_votes(
            bit_votes,
            workspace_sdr[: self.config.workspace_posting_bits],
            self.workspace_bit_to_event_ids,
            weight=1.0,
        )
        for event_id, _score in heapq.nlargest(
            self.config.candidate_pool_size,
            bit_votes.items(),
            key=lambda item: item[1],
        ):
            if event_id in self.event_lookup and event_id not in seen:
                seen.add(event_id)
                candidate_ids.append(event_id)
        self._extend_candidate_ids(candidate_ids, seen, reversed(self.buffer))
        return candidate_ids

    def _extend_candidate_ids(
        self,
        candidate_ids: list[int],
        seen: set[int],
        source,
    ) -> None:
        if source is None:
            return
        if self.config.indexed_recent_events <= 0:
            return
        added = 0
        for item in source:
            event_id = item.event_id if isinstance(item, ReplayEvent) else int(item)
            if event_id not in self.event_lookup or event_id in seen:
                continue
            seen.add(event_id)
            candidate_ids.append(event_id)
            added += 1
            if added >= self.config.indexed_recent_events:
                break

    def _collect_posting_votes(
        self,
        bit_votes: Counter[int],
        bits: tuple[int, ...],
        postings: dict[int, deque[int]],
        weight: float,
    ) -> None:
        for bit in bits:
            for event_id in postings.get(int(bit), ()):
                if event_id in self.event_lookup:
                    bit_votes[event_id] += weight

    def _input_anchor(self, sdr: tuple[int, ...]) -> tuple[int, ...]:
        return sdr[: self.config.observation_anchor_bits]

    def _workspace_anchor(self, sdr: tuple[int, ...]) -> tuple[int, ...]:
        return sdr[: self.config.workspace_anchor_bits]

    def _evict_event(self, event: ReplayEvent) -> None:
        if event.event_id in self.event_lookup:
            del self.event_lookup[event.event_id]
        self._purge_event_from_index(
            self.clone_to_event_ids,
            [event.clone_id] if event.clone_id is not None else [],
            event.event_id,
        )
        self._purge_event_from_index(
            self.input_anchor_to_event_ids,
            [self._input_anchor(event.input_sdr)],
            event.event_id,
        )
        self._purge_event_from_index(
            self.workspace_anchor_to_event_ids,
            [self._workspace_anchor(event.workspace_sdr)],
            event.event_id,
        )
        self._purge_event_from_index(
            self.input_bit_to_event_ids,
            event.input_sdr[: self.config.input_posting_bits],
            event.event_id,
        )
        self._purge_event_from_index(
            self.workspace_bit_to_event_ids,
            event.workspace_sdr[: self.config.workspace_posting_bits],
            event.event_id,
        )

    def _purge_event_from_index(self, index_map, keys, event_id: int) -> None:
        for key in keys:
            bucket = index_map.get(key)
            if not bucket:
                continue
            filtered = deque(item for item in bucket if int(item) != event_id)
            if filtered:
                index_map[key] = filtered
            else:
                del index_map[key]

    def _update_long_term_pattern(
        self,
        clone_id: int | None,
        event: ReplayEvent,
        cluster_predictions: dict[int, tuple[int, ...]],
    ) -> None:
        if clone_id is None:
            return
        clone = self.clones[clone_id]
        if clone.visits < self.config.long_term_support_threshold:
            return

        pattern = self.long_term_patterns.get(clone_id)
        if pattern is None:
            if len(self.long_term_patterns) >= self.config.long_term_max_patterns:
                oldest_clone_id = min(
                    self.long_term_patterns,
                    key=lambda item: self.long_term_patterns[item].support,
                )
                del self.long_term_patterns[oldest_clone_id]
            pattern = LongTermPattern(
                pattern_id=self.next_pattern_id,
                source_clone_id=clone_id,
            )
            self.next_pattern_id += 1
            self.long_term_patterns[clone_id] = pattern

        pattern.support += 1
        for bit in event.input_sdr:
            pattern.bit_counts[int(bit)] += 2
        for bit in event.completed_sdr:
            pattern.bit_counts[int(bit)] += 1
        for predicted_sdr in cluster_predictions.values():
            for bit in predicted_sdr:
                pattern.bit_counts[int(bit)] += 1
        pattern.invalidate_cache()

    def _matching_long_term_patterns(
        self,
        cue_sdr: tuple[int, ...],
        matched_clone_id: int | None,
    ) -> list[LongTermPattern]:
        patterns = list(self.long_term_patterns.values())
        if matched_clone_id is not None and matched_clone_id in self.long_term_patterns:
            prioritized = [self.long_term_patterns[matched_clone_id]]
            prioritized.extend(
                pattern
                for pattern in patterns
                if pattern.source_clone_id != matched_clone_id
                and _overlap_ratio(pattern.prototype(len(cue_sdr) or 1), cue_sdr) > 0.0
            )
            return prioritized[: self.config.completion_candidates]

        return heapq.nlargest(
            self.config.completion_candidates,
            patterns,
            key=lambda pattern: _overlap_ratio(pattern.prototype(len(cue_sdr) or 1), cue_sdr),
        )
