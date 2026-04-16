from __future__ import annotations

from ..core.types import BrocaState, ConflictState, OFCPolicyState, WernickeState
from ..cortex.htm import overlap_ratio


class ResponseRenderer:
    def render(
        self,
        wernicke_state: WernickeState,
        broca_state: BrocaState,
        policy_state: OFCPolicyState | None = None,
        conflict_state: ConflictState | None = None,
    ) -> str:
        sentences = self._decode_surface_units(broca_state)
        sentences = [self._normalize_sentence(sentence) for sentence in sentences]
        sentences = [sentence for sentence in sentences if sentence]

        if not sentences:
            for unit in broca_state.surface_sentence_units:
                sentence = self._normalize_sentence(unit)
                if sentence:
                    sentences.append(sentence)

        if not sentences:
            sentences.append("I do not have enough grounded memory to form a grammatical answer.")

        if policy_state is not None and policy_state.response_policy == "hedged_answer":
            sentences[0] = self._normalize_sentence(f"Based on limited recalled evidence, {sentences[0].lower()}")

        if wernicke_state.query_constraints.detail_strength >= 0.55 and len(sentences) == 1:
            sentences.append("This response was assembled from recalled memory traces and a grammatical response plan.")

        if (
            conflict_state is not None
            and conflict_state.repair_required
            and policy_state is not None
            and policy_state.uncertainty_style == "explicit"
        ):
            sentences.append("Some internal cues remained in conflict, so this answer favors the most stable recalled pattern.")

        return " ".join(sentences)

    def _decode_surface_units(self, broca_state: BrocaState) -> list[str]:
        if not broca_state.surface_candidates or not broca_state.surface_candidate_sdrs:
            return []

        scored = []
        for index, (candidate, candidate_sdr) in enumerate(
            zip(broca_state.surface_candidates, broca_state.surface_candidate_sdrs)
        ):
            normalized_candidate = " ".join(candidate.split()).strip()
            score = (
                overlap_ratio(candidate_sdr, broca_state.utterance_sdr)
                + (0.5 * overlap_ratio(candidate_sdr, broca_state.response_plan_sdr))
            )
            lowered = normalized_candidate.lower()
            if lowered.startswith("question:") or normalized_candidate.endswith("?"):
                score -= 1.0
            if lowered.startswith("answer:"):
                score += 0.25
            if normalized_candidate == broca_state.message_plan.central_claim:
                score += 0.9
            if normalized_candidate in broca_state.surface_sentence_units:
                score += 0.45
            scored.append((score, -index, candidate))

        scored.sort(reverse=True)
        selected: list[str] = []
        for _score, _neg_index, candidate in scored:
            normalized = " ".join(candidate.split()).strip()
            if not normalized:
                continue
            if normalized in selected:
                continue
            selected.append(normalized)
            if len(selected) >= broca_state.syntax_frame.sentence_count:
                break
        return selected

    def _normalize_sentence(self, text: str) -> str:
        normalized = " ".join(text.split()).strip()
        if not normalized:
            return ""
        if normalized[-1] not in ".!?":
            normalized += "."
        normalized = normalized[0].upper() + normalized[1:]
        return normalized
