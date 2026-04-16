from __future__ import annotations

from ..core.config import ControllerConfig
from ..cortex.htm import HTMControlRegion
from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import BrocaState, GateDecision, OFCPolicyState


class BasalGangliaGate:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="basal_ganglia",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )

    def select(
        self,
        candidates: tuple[BrocaState, ...],
        policy_state: OFCPolicyState,
    ) -> tuple[BrocaState, GateDecision]:
        scored = []
        for index, candidate in enumerate(candidates):
            telemetry = self.region.observe(
                self.encoder.encode(self.vectorizer.encode(self._descriptor(candidate, policy_state))),
                commit=False,
            )
            scored.append((self._score(candidate, policy_state, telemetry), index, candidate))
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        _, selected_index, selected = scored[0]
        selected_telemetry = self.region.observe(
            self.encoder.encode(self.vectorizer.encode(self._descriptor(selected, policy_state))),
            commit=True,
        )
        suppressed = tuple(index for _, index, _ in scored[1:])
        confidence_gap = scored[0][0] - (scored[1][0] if len(scored) > 1 else 0.0)
        decision = GateDecision(
            selected_plan_index=selected_index,
            suppressed_plan_indices=suppressed,
            selection_confidence=max(
                0.0,
                min(1.0, 0.5 + confidence_gap + (selected_telemetry.prediction_confidence * 0.25)),
            ),
            gate_mode="winner_take_most",
            region_telemetry=selected_telemetry,
        )
        return selected, decision

    def _descriptor(self, candidate: BrocaState, policy_state: OFCPolicyState) -> str:
        tokens = [
            f"frame_{candidate.syntax_frame.frame_type}",
            f"verbosity_{policy_state.verbosity_bias}",
            f"policy_{policy_state.response_policy}",
            f"sentences_{len(candidate.surface_sentence_units)}",
        ]
        tokens.extend(f"term_{term}" for term in candidate.lexical_plan.selected_terms[:6])
        return " ".join(tokens)

    def _score(self, candidate: BrocaState, policy_state: OFCPolicyState, telemetry) -> float:
        score = float(len(candidate.surface_sentence_units))
        if policy_state.verbosity_bias == "concise":
            score -= max(0, len(candidate.surface_sentence_units) - 1) * 1.5
        elif policy_state.verbosity_bias == "detailed":
            score += len(candidate.message_plan.support_points) * 0.5
        if policy_state.response_policy == "hedged_answer":
            score += 0.1
        return score + telemetry.prediction_confidence - (telemetry.mean_surprise * 0.5)
