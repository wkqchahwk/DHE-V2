from __future__ import annotations

from dataclasses import asdict
import heapq
from typing import Sequence

from ..core.config import DHEConfig
from ..adapters.encoder import DenseToSDREncoder
from ..memory.hippocampus import HippocampusBuffer
from ..cortex.htm import LocalHTMCluster, overlap_ratio
from ..memory.sgw import SparseGlobalWorkspace
from ..core.types import ClusterSignal, CompletionResult, ReplayEvent, SleepMetrics, TickMetrics
from ..memory.white_matter import WhiteMatterESN


class DHEEngine:
    def __init__(self, config: DHEConfig):
        self.config = config
        self.encoder = DenseToSDREncoder(config.encoder)
        self.clusters = [LocalHTMCluster(cluster_cfg) for cluster_cfg in config.clusters]
        self.sgw = SparseGlobalWorkspace(config.sgw)
        self.white_matter = WhiteMatterESN(config.esn)
        self.hippocampus = HippocampusBuffer(config.hippocampus)
        self.last_workspace_sdr: tuple[int, ...] = ()
        self.last_active_cluster_ids: tuple[int, ...] = ()
        self.last_sleep_tick = -10**9

    def step(self, dense_input: Sequence[float], tick: int) -> TickMetrics:
        phase_tag = tick % self.config.scheduler.phase_buckets
        input_sdr = self.encoder.encode(dense_input)
        cluster_predictions = {
            cluster.config.cluster_id: cluster.predict() for cluster in self.clusters
        }
        completion = self.complete_input(input_sdr, cluster_predictions)
        cortical_input = completion.completed_sdr or input_sdr
        active_cluster_ids = self._select_active_clusters(
            cortical_input,
            cluster_predictions,
            tick,
        )
        active_cluster_set = set(active_cluster_ids)

        signals: list[ClusterSignal] = []
        surprise_total = 0.0
        for cluster in self.clusters:
            predicted_sdr = cluster_predictions[cluster.config.cluster_id]
            is_active = cluster.config.cluster_id in active_cluster_set
            if is_active:
                predicted_sdr, surprise, novelty = cluster.evaluate(cortical_input, predicted_sdr)
            else:
                predicted_sdr, surprise, novelty = predicted_sdr, 0.0, 0.0
            surprise_total += surprise
            signals.append(
                ClusterSignal(
                    cluster_id=cluster.config.cluster_id,
                    sdr=cortical_input if is_active else (),
                    predicted_sdr=predicted_sdr,
                    surprise=surprise,
                    novelty=novelty,
                    persistence=(1.0 - cluster.recent_surprise) if is_active else 0.0,
                )
            )

        workspace_sdr = self.sgw.gate(signals)
        reservoir_norm = self.white_matter.step(workspace_sdr)
        self.last_workspace_sdr = workspace_sdr
        self.last_active_cluster_ids = active_cluster_ids

        for cluster in self.clusters:
            if cluster.config.cluster_id in active_cluster_set:
                cluster.commit(cortical_input)

        cluster_count = len(active_cluster_ids)
        surprise_mean = (surprise_total / cluster_count) if cluster_count else 0.0
        event = ReplayEvent(
            tick=tick,
            phase_tag=phase_tag,
            input_sdr=tuple(cortical_input),
            workspace_sdr=tuple(workspace_sdr),
            reservoir_norm=reservoir_norm,
            surprise_mean=float(surprise_mean),
            completed_sdr=tuple(completion.completed_sdr),
            recalled_pattern_ids=tuple(completion.recalled_pattern_ids),
        )
        self.hippocampus.store(event, cluster_predictions=cluster_predictions)
        separation_pressure = self.hippocampus.separation_pressure()
        auto_sleep_triggered = False
        sleep_notification = ""
        if self._should_auto_sleep(separation_pressure, tick):
            self.sleep_cycle()
            self.last_sleep_tick = tick
            self.hippocampus.reset_separation_pressure()
            auto_sleep_triggered = True
            sleep_notification = (
                "Auto sleep triggered: hippocampal pattern separation exhausted "
                f"({separation_pressure.dominant_signal})."
            )

        return TickMetrics(
            tick=tick,
            phase_tag=phase_tag,
            active_bits=len(cortical_input),
            workspace_bits=len(workspace_sdr),
            surprise_mean=float(surprise_mean),
            replay_size=len(self.hippocampus.buffer),
            active_clusters=len(active_cluster_ids),
            completed_bits=len(completion.completed_sdr),
            recalled_patterns=len(completion.recalled_pattern_ids),
            matched_clone_id=completion.matched_clone_id if completion.matched_clone_id is not None else -1,
            hippocampal_pressure=separation_pressure.pressure_score,
            sleep_requested=separation_pressure.should_request_sleep,
            sleep_request_reason=separation_pressure.dominant_signal,
            auto_sleep_triggered=auto_sleep_triggered,
            sleep_notification=sleep_notification,
        )

    def replay_summary(self) -> dict[str, float]:
        return self.hippocampus.replay_statistics()

    def sleep_cycle(self) -> SleepMetrics:
        replay_sequences = self.hippocampus.sample_sleep_sequences()
        pattern_prototypes = self.hippocampus.sample_sleep_patterns(self.config.encoder.active_bits)

        replay_transitions = 0
        reservoir_norms: list[float] = []
        pruned_transitions = 0
        strengthened_edges = 0

        for sequence in replay_sequences:
            workspace_sequence = [event.workspace_sdr for event in sequence]
            reservoir_norms.append(self.white_matter.replay(workspace_sequence, preserve_state=True))
            pruned, strengthened = self.white_matter.sleep_consolidate(workspace_sequence)
            pruned_transitions += pruned
            strengthened_edges += strengthened

            for previous_event, current_event in zip(sequence, sequence[1:]):
                replay_transitions += 1
                for cluster in self.clusters:
                    cluster.reinforce_transition(
                        previous_event.input_sdr,
                        current_event.input_sdr,
                        weight=self.config.hippocampus.sleep_replay_weight,
                        decay_existing=False,
                    )

        for prototype in pattern_prototypes:
            if len(prototype) < 2:
                continue
            split = max(1, len(prototype) // 2)
            previous_pattern = tuple(prototype[:split])
            current_pattern = tuple(prototype[split:])
            for cluster in self.clusters:
                cluster.reinforce_transition(
                    previous_pattern,
                    current_pattern,
                    weight=self.config.hippocampus.sleep_pattern_weight,
                    decay_existing=False,
                )

        for cluster in self.clusters:
            pruned, strengthened = cluster.sleep_consolidate()
            pruned_transitions += pruned
            strengthened_edges += strengthened

        pruned_clones, pruned_patterns = self.hippocampus.sleep_consolidate()
        updated_gate_floor = self.sgw.sleep_consolidate()
        mean_reservoir_norm = float(sum(reservoir_norms) / len(reservoir_norms)) if reservoir_norms else 0.0
        return SleepMetrics(
            replay_sequences=len(replay_sequences),
            replay_transitions=replay_transitions,
            pattern_passes=len(pattern_prototypes),
            mean_reservoir_norm=mean_reservoir_norm,
            pruned_transitions=pruned_transitions,
            strengthened_edges=strengthened_edges,
            pruned_clones=pruned_clones,
            pruned_patterns=pruned_patterns,
            updated_gate_floor=updated_gate_floor,
        )

    def describe_config(self) -> dict:
        return asdict(self.config)

    def complete_input(
        self,
        input_sdr: tuple[int, ...],
        cluster_predictions: dict[int, tuple[int, ...]],
    ) -> CompletionResult:
        predicted_union = tuple(
            sorted({bit for prediction in cluster_predictions.values() for bit in prediction})
        )
        if (
            predicted_union
            and overlap_ratio(predicted_union, input_sdr) >= self.config.scheduler.completion_skip_threshold
        ):
            return CompletionResult(
                completed_sdr=input_sdr,
                matched_clone_id=None,
                recalled_pattern_ids=tuple(),
                source_event_ticks=tuple(),
            )
        return self.hippocampus.complete_pattern(
            cue_sdr=input_sdr,
            workspace_sdr=self.last_workspace_sdr,
            cluster_predictions=cluster_predictions,
            target_bits=self.config.encoder.active_bits,
        )

    def _should_auto_sleep(self, separation_pressure, tick: int) -> bool:
        if not self.config.scheduler.auto_sleep_on_exhaustion:
            return False
        if not separation_pressure.separation_exhausted:
            return False
        if (tick - self.last_sleep_tick) < self.config.scheduler.auto_sleep_cooldown_ticks:
            return False
        return True

    def _select_active_clusters(
        self,
        cortical_input: tuple[int, ...],
        cluster_predictions: dict[int, tuple[int, ...]],
        tick: int,
    ) -> tuple[int, ...]:
        if not self.clusters:
            return ()

        candidates: list[tuple[float, int]] = []
        forced_active: set[int] = set(self.last_active_cluster_ids)
        min_active = min(self.config.scheduler.min_active_clusters, len(self.clusters))

        for cluster in self.clusters:
            cluster_id = cluster.config.cluster_id
            predicted_sdr = cluster_predictions[cluster_id]
            prediction_overlap = overlap_ratio(predicted_sdr, cortical_input)
            stability = 1.0 - cluster.recent_surprise
            score = (prediction_overlap * 0.7) + (stability * 0.3)
            if prediction_overlap > 0.0:
                forced_active.add(cluster_id)
            if cluster.recent_surprise >= self.config.scheduler.surprise_wake_threshold:
                forced_active.add(cluster_id)
            if (
                self.config.scheduler.dormant_recheck_interval > 0
                and (tick + cluster_id) % self.config.scheduler.dormant_recheck_interval == 0
            ):
                forced_active.add(cluster_id)
            candidates.append((score, cluster_id))

        if len(forced_active) < min_active:
            for _, cluster_id in heapq.nlargest(min_active, candidates):
                forced_active.add(cluster_id)

        return tuple(sorted(forced_active))
