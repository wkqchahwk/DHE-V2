from __future__ import annotations

from ..core.config import ControllerConfig
from ..cortex.htm import HTMControlRegion
from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import OFCPolicyState, WernickeState


class OFCPolicyLayer:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.config = config
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="ofc_vmpfc",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )

    def decide(
        self,
        wernicke_state: WernickeState,
        grounded_memory_count: int,
        conflict_score: float,
    ) -> OFCPolicyState:
        constraints = wernicke_state.query_constraints
        requested_detail = "detailed" if constraints.detail_strength >= 0.55 else "concise"
        requires_fact = constraints.fact_strength >= max(
            constraints.explanation_strength,
            constraints.procedural_strength,
        )
        response_mode = "fact" if requires_fact else "explanation"
        descriptor = " ".join(
            [
                f"detail_{requested_detail}",
                f"mode_{response_mode}",
                f"fact_{int(constraints.fact_strength * 10)}",
                f"explain_{int(constraints.explanation_strength * 10)}",
                f"proc_{int(constraints.procedural_strength * 10)}",
                f"grounded_{min(grounded_memory_count, 4)}",
                f"conflict_{int(conflict_score * 10)}",
            ]
        )
        telemetry = self.region.observe(
            self.encoder.encode(self.vectorizer.encode(descriptor)),
            commit=True,
        )
        if grounded_memory_count == 0 and requires_fact:
            response_policy = "hedged_answer"
            safety_gate = "limited_grounding"
        else:
            response_policy = "direct_answer"
            safety_gate = "open"

        if requested_detail == "detailed" and grounded_memory_count > 1 and telemetry.burst_rate < 0.5:
            verbosity_bias = "detailed"
        elif conflict_score > self.config.conflict_threshold or telemetry.mean_surprise >= self.config.conflict_threshold:
            verbosity_bias = "concise"
        else:
            verbosity_bias = "concise" if requested_detail == "concise" else "balanced"

        uncertainty_style = (
            "explicit"
            if conflict_score > self.config.conflict_threshold or telemetry.burst_rate >= 0.5
            else "implicit"
        )
        return OFCPolicyState(
            response_policy=response_policy,
            verbosity_bias=verbosity_bias,
            safety_gate=safety_gate,
            uncertainty_style=uncertainty_style,
            region_telemetry=telemetry,
        )
