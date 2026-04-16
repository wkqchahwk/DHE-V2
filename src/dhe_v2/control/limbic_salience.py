from __future__ import annotations

from ..core.config import ControllerConfig
from ..cortex.htm import HTMControlRegion
from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import MemoryTrace, SalienceState, WernickeState


class LimbicSalienceLayer:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.config = config
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="limbic_salience",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )

    def evaluate(
        self,
        wernicke_state: WernickeState,
        memories: list[MemoryTrace],
        source_ticks: tuple[int, ...],
    ) -> SalienceState:
        focus_targets = wernicke_state.concept_graph.focus_terms[:4]
        weights = []
        focus_set = set(focus_targets)
        source_tick_set = set(source_ticks)
        telemetry_for_return = None

        for memory in memories:
            memory_terms = {token for token in memory.tokens if len(token) > 2}
            overlap = len(focus_set & memory_terms)
            source_bonus = self.config.recall_bias_boost if memory.tick in source_tick_set else 0.0
            qa_bonus = 0.2 if memory.record_type == "qa" else 0.0
            descriptor_tokens = [f"focus_{term}" for term in focus_targets]
            descriptor_tokens.extend(f"memory_{term}" for term in tuple(memory_terms)[:6])
            descriptor_tokens.append(f"record_{memory.record_type}")
            if memory.tick in source_tick_set:
                descriptor_tokens.append("source_recalled")
            telemetry = self.region.observe(
                self.encoder.encode(self.vectorizer.encode(" ".join(descriptor_tokens))),
                commit=False,
            )
            if telemetry_for_return is None or telemetry.prediction_confidence > telemetry_for_return.prediction_confidence:
                telemetry_for_return = telemetry
            weight = (
                float(overlap)
                + source_bonus
                + qa_bonus
                + telemetry.prediction_confidence
                - (telemetry.mean_surprise * 0.25)
            )
            weights.append((memory.tick, weight))

        weights.sort(key=lambda item: (item[1], item[0]), reverse=True)
        for tick, _ in weights[:2]:
            memory = next((item for item in memories if item.tick == tick), None)
            if memory is None:
                continue
            memory_terms = {token for token in memory.tokens if len(token) > 2}
            descriptor_tokens = [f"focus_{term}" for term in focus_targets]
            descriptor_tokens.extend(f"memory_{term}" for term in tuple(memory_terms)[:6])
            descriptor_tokens.append(f"record_{memory.record_type}")
            if memory.tick in source_tick_set:
                descriptor_tokens.append("source_recalled")
            telemetry_for_return = self.region.observe(
                self.encoder.encode(self.vectorizer.encode(" ".join(descriptor_tokens))),
                commit=True,
            )
        recall_bias = "focused" if weights and weights[0][1] > 1.0 else "broad"
        return SalienceState(
            focus_targets=focus_targets,
            memory_weights=tuple(weights),
            recall_bias=recall_bias,
            region_telemetry=telemetry_for_return
            if telemetry_for_return is not None
            else self.region.observe((), commit=False),
        )
