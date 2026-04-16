from __future__ import annotations

from ..core.config import ControllerConfig
from ..cortex.htm import HTMControlRegion
from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import BrocaState, ConflictState, MemoryTrace, WernickeState


class ACCConflictMonitor:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.config = config
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="acc",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )

    def inspect(
        self,
        wernicke_state: WernickeState,
        memories: list[MemoryTrace],
        broca_state: BrocaState | None = None,
    ) -> ConflictState:
        focus_terms = set(wernicke_state.concept_graph.focus_terms)
        focus_bits = set(wernicke_state.concept_graph.focus_prototype_sdr)
        memory_terms = {
            token
            for memory in memories
            for token in memory.tokens
            if len(token) > 2
        }
        memory_bits = {
            bit
            for memory in memories
            for bit in memory.semantic_sdr
        }
        syntax_marker = "syntax_unknown"
        if broca_state is not None:
            syntax_marker = f"syntax_{broca_state.syntax_frame.frame_type}"
        descriptor_tokens = [
            f"fact_{int(wernicke_state.query_constraints.fact_strength * 10)}",
            f"explain_{int(wernicke_state.query_constraints.explanation_strength * 10)}",
            f"proc_{int(wernicke_state.query_constraints.procedural_strength * 10)}",
            syntax_marker,
        ]
        descriptor_tokens.extend(f"focus_{term}" for term in tuple(focus_terms)[:4])
        descriptor_tokens.extend(f"focusbit_{bit}" for bit in tuple(sorted(focus_bits))[:6])
        descriptor_tokens.extend(f"memory_{term}" for term in tuple(memory_terms)[:6])
        telemetry = self.region.observe(
            self.encoder.encode(self.vectorizer.encode(" ".join(descriptor_tokens))),
            commit=True,
        )
        semantic_conflict = 0.0 if not focus_terms else 1.0 - (
            len(focus_terms & memory_terms) / max(1, len(focus_terms))
        )
        if focus_bits:
            semantic_conflict = 0.5 * semantic_conflict + 0.5 * (
                1.0 - (len(focus_bits & memory_bits) / max(1, len(focus_bits)))
            )
        recall_mismatch = 1.0 if not memories else telemetry.mean_surprise * 0.5
        syntax_conflict = 0.0
        if broca_state is not None and not broca_state.surface_sentence_units:
            syntax_conflict = 1.0
        conflict_score = (
            (semantic_conflict * 0.45)
            + (recall_mismatch * 0.2)
            + (syntax_conflict * 0.1)
            + (telemetry.mean_surprise * 0.15)
            + (telemetry.burst_rate * 0.1)
        )
        return ConflictState(
            conflict_score=conflict_score,
            semantic_conflict=semantic_conflict,
            recall_mismatch=recall_mismatch,
            syntax_conflict=syntax_conflict,
            repair_required=conflict_score >= self.config.conflict_threshold or telemetry.burst_rate >= 0.5,
            region_telemetry=telemetry,
        )
