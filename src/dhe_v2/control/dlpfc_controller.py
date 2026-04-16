from __future__ import annotations

from ..core.config import ControllerConfig
from ..cortex.htm import HTMControlRegion
from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import ComputeBudgetPolicy, DLPFCState, SDRArray, WernickeState


class DLPFCController:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.config = config
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="dlpfc",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )

    def plan(
        self,
        wernicke_state: WernickeState,
        cluster_predictions: dict[int, SDRArray],
    ) -> DLPFCState:
        descriptor = self._descriptor(wernicke_state, cluster_predictions)
        telemetry = self.region.observe(self._encode_descriptor(descriptor), commit=True)
        bootstrap_confidence = self._bootstrap_confidence(
            wernicke_state.semantic_context_sdr,
            cluster_predictions,
        )
        prediction_confidence = max(telemetry.prediction_confidence, bootstrap_confidence)
        mode = "fast" if prediction_confidence >= self.config.fast_path_threshold else "full"
        force_fast_path = self.config.fast_path_threshold <= 0.0
        requested_detail = self._requested_detail(wernicke_state)
        max_memory_items = (
            self.config.concise_memory_items
            if mode == "fast" and requested_detail == "concise"
            else self.config.detailed_memory_items
        )
        active_subtasks = (
            "semantic_parse",
            "retrieval_cueing",
            "response_planning",
        )
        if mode == "full" or telemetry.burst_rate > 0.0:
            active_subtasks += ("conflict_check",)
        if mode == "full" or telemetry.mean_surprise >= self.config.conflict_threshold:
            active_subtasks += ("repair_loop",)

        return DLPFCState(
            goal_state="answer_question",
            active_subtasks=active_subtasks,
            compute_budget=ComputeBudgetPolicy(
                mode=mode,
                prediction_confidence=prediction_confidence,
                reuse_predicted_parse=mode == "fast" and (telemetry.burst_rate < 0.5 or force_fast_path),
                skip_deep_recall=mode == "fast" and (telemetry.burst_rate < 0.5 or force_fast_path),
                max_memory_items=max_memory_items,
                allow_repair_loop=mode == "full" or telemetry.mean_surprise >= self.config.conflict_threshold,
            ),
            region_telemetry=telemetry,
        )

    def _descriptor(
        self,
        wernicke_state: WernickeState,
        cluster_predictions: dict[int, SDRArray],
    ) -> str:
        constraints = wernicke_state.query_constraints
        tokens = [
            "goal_answer",
            f"fact_{int(constraints.fact_strength * 10)}",
            f"explain_{int(constraints.explanation_strength * 10)}",
            f"proc_{int(constraints.procedural_strength * 10)}",
            f"detail_{int(constraints.detail_strength * 10)}",
            f"ground_{int(constraints.grounding_strength * 10)}",
        ]
        tokens.extend(f"focus_{bit}" for bit in wernicke_state.concept_graph.focus_prototype_sdr[:8])
        for cluster_id, prediction in sorted(cluster_predictions.items()):
            tokens.append(f"cluster_{cluster_id}")
            tokens.extend(f"pred_{bit}" for bit in prediction[:4])
        return " ".join(tokens)

    def _encode_descriptor(self, descriptor: str) -> tuple[int, ...]:
        return self.encoder.encode(self.vectorizer.encode(descriptor))

    def _bootstrap_confidence(
        self,
        semantic_context_sdr: SDRArray,
        cluster_predictions: dict[int, SDRArray],
    ) -> float:
        cue_bits = set(semantic_context_sdr)
        if not cue_bits or not cluster_predictions:
            return 0.0
        predicted_union = set()
        for prediction in cluster_predictions.values():
            predicted_union.update(prediction)
        if not predicted_union:
            return 0.0
        overlap = len(cue_bits & predicted_union)
        return overlap / len(cue_bits)

    def _requested_detail(self, wernicke_state: WernickeState) -> str:
        return "detailed" if wernicke_state.query_constraints.detail_strength >= 0.55 else "concise"
