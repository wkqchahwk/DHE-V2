from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import math

from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.config import ControllerConfig
from ..core.types import ConceptGraph, MemoryTrace, QueryConstraints, WernickeState
from .htm import HTMControlRegion, overlap_ratio


FUNCTION_TOKENS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "does",
    "did",
    "have",
    "has",
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
}


class WernickeRegion:
    def __init__(self, config: ControllerConfig, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.vectorizer = vectorizer
        self.encoder = encoder
        self.region = HTMControlRegion(
            region_name="wernicke",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )
        self.intent_region = HTMControlRegion(
            region_name="wernicke_intent",
            cluster_count=config.region_cluster_count,
            prediction_top_k=config.region_prediction_top_k,
            surprise_threshold=config.region_surprise_threshold,
        )
        self.documents_seen = 0
        self.term_document_frequency: Counter[str] = Counter()
        self.term_cluster_support: dict[str, Counter[int]] = defaultdict(Counter)
        self.intent_cluster_support: dict[str, Counter[int]] = defaultdict(Counter)
        self.memory_bank: list[MemoryTrace] = []

    def learn_memory(self, memory: MemoryTrace) -> None:
        telemetry = self.region.observe(memory.semantic_sdr, commit=True)
        intent_label = self._intent_label_for_memory(memory)
        intent_telemetry = self.intent_region.observe(memory.semantic_sdr, commit=True)
        tokens = self._content_tokens(memory.tokens)
        if not tokens:
            tokens = ()
        self.documents_seen += 1
        for token in set(tokens):
            self.term_document_frequency[token] += 1
            for cluster_id in telemetry.active_cluster_ids:
                self.term_cluster_support[token][cluster_id] += 1
        for cluster_id in intent_telemetry.active_cluster_ids:
            self.intent_cluster_support[intent_label][cluster_id] += 1
        self.memory_bank.append(memory)

    def analyze(self, question: str) -> WernickeState:
        tokens = tuple(self.vectorizer.tokenize(question))
        semantic_context_sdr = self.encoder.encode(self.vectorizer.encode(question))
        telemetry = self.region.observe(semantic_context_sdr, commit=False)
        intent_telemetry = self.intent_region.observe(semantic_context_sdr, commit=False)
        matched_memories = self._match_memories(semantic_context_sdr)
        focus_terms = self._focus_terms(tokens, telemetry.active_cluster_ids, matched_memories)
        support_terms = self._support_terms(tokens, focus_terms, matched_memories)
        intent_state = self._intent_state(intent_telemetry.active_cluster_ids, matched_memories)
        focus_prototype_sdr = self._prototype_from_memories(
            semantic_context_sdr,
            matched_memories,
            focus_terms,
            limit=max(8, len(semantic_context_sdr)),
        )
        support_prototype_sdr = self._prototype_from_memories(
            semantic_context_sdr,
            matched_memories,
            support_terms,
            limit=max(8, len(semantic_context_sdr)),
        )
        relation_state = self._relation_state(
            matched_memories,
            intent_state,
            focus_prototype_sdr,
            support_prototype_sdr,
        )

        intent_seed = " ".join(focus_terms or support_terms or self._content_tokens(tokens) or tokens)
        intent_sdr = self.encoder.encode(self.vectorizer.encode(intent_seed or question))

        return WernickeState(
            intent_sdr=intent_sdr,
            semantic_context_sdr=semantic_context_sdr,
            query_constraints=QueryConstraints(
                fact_strength=intent_state["fact_strength"],
                explanation_strength=intent_state["explanation_strength"],
                procedural_strength=intent_state["procedural_strength"],
                detail_strength=intent_state["detail_strength"],
                grounding_strength=intent_state["grounding_strength"],
            ),
            concept_graph=ConceptGraph(
                focus_terms=focus_terms,
                support_terms=support_terms,
                focus_prototype_sdr=focus_prototype_sdr,
                support_prototype_sdr=support_prototype_sdr,
                relation_prototype_sdr=relation_state["relation_prototype_sdr"],
                causal_strength=relation_state["causal_strength"],
                definition_strength=relation_state["definition_strength"],
                contextual_strength=relation_state["contextual_strength"],
                procedural_strength=relation_state["procedural_strength"],
            ),
            message_seed=intent_seed or question,
        )

    def _content_tokens(self, tokens: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            token
            for token in tokens
            if len(token) > 2
            and any(character.isalpha() for character in token)
            and not self._is_low_information_token(token)
        )

    def _focus_terms(
        self,
        question_tokens: tuple[str, ...],
        active_cluster_ids: tuple[int, ...],
        matched_memories: list[MemoryTrace],
    ) -> tuple[str, ...]:
        token_scores: Counter[str] = Counter()
        content_tokens = self._content_tokens(question_tokens)
        active_clusters = set(active_cluster_ids)

        for token in content_tokens:
            token_scores[token] += 1.5 * self._information_weight(token)

        for token, cluster_support in self.term_cluster_support.items():
            if self._is_low_information_token(token):
                continue
            cluster_alignment = sum(
                weight for cluster_id, weight in cluster_support.items() if cluster_id in active_clusters
            )
            if cluster_alignment <= 0.0:
                continue
            token_scores[token] += cluster_alignment * self._information_weight(token)

        for memory in matched_memories:
            for token in self._content_tokens(memory.tokens):
                if self._is_low_information_token(token):
                    continue
                token_scores[token] += 0.5 * self._information_weight(token)

        ordered = [
            token
            for token, _score in token_scores.most_common()
            if token in content_tokens or token_scores[token] > 1.0
        ]
        return tuple(ordered[:6])

    def _support_terms(
        self,
        question_tokens: tuple[str, ...],
        focus_terms: tuple[str, ...],
        matched_memories: list[MemoryTrace],
    ) -> tuple[str, ...]:
        support_votes: Counter[str] = Counter()
        focus_set = set(focus_terms)
        for token in self._content_tokens(question_tokens):
            if token in focus_set:
                continue
            support_votes[token] += self._information_weight(token)
        for memory in matched_memories:
            for token in self._content_tokens(memory.tokens):
                if self._is_low_information_token(token):
                    continue
                if token in focus_set:
                    continue
                support_votes[token] += 0.5 * self._information_weight(token)
        return tuple(token for token, _score in support_votes.most_common(6))

    def _match_memories(self, question_sdr: tuple[int, ...]) -> list[MemoryTrace]:
        if not self.memory_bank:
            return []
        scored = [
            (overlap_ratio(question_sdr, memory.semantic_sdr), memory)
            for memory in self.memory_bank
        ]
        scored.sort(key=lambda item: (item[0], item[1].tick), reverse=True)
        return [memory for score, memory in scored[:4] if score > 0.0]

    def _intent_label_for_memory(self, memory: MemoryTrace) -> str:
        if memory.record_type == "qa":
            return "fact"
        if memory.record_type == "instruction":
            return "procedural"
        return "explanation"

    def _intent_state(
        self,
        active_cluster_ids: tuple[int, ...],
        matched_memories: list[MemoryTrace],
    ) -> dict[str, float]:
        votes: Counter[str] = Counter()
        active_clusters = set(active_cluster_ids)
        for label, support in self.intent_cluster_support.items():
            votes[label] += sum(weight for cluster_id, weight in support.items() if cluster_id in active_clusters)
        for memory in matched_memories:
            memory_label = self._intent_label_for_memory(memory)
            memory_weight = 4 if memory.record_type == "qa" else 2
            votes[memory_label] += memory_weight
        fact_strength = self._normalized_vote(votes, "fact")
        explanation_strength = self._normalized_vote(votes, "explanation")
        procedural_strength = self._normalized_vote(votes, "procedural")
        grounding_strength = min(1.0, len(matched_memories) / 3.0)
        detail_strength = min(
            1.0,
            (0.45 * grounding_strength)
            + (0.25 * explanation_strength)
            + (0.30 * procedural_strength),
        )
        return {
            "fact_strength": fact_strength,
            "explanation_strength": explanation_strength,
            "procedural_strength": procedural_strength,
            "detail_strength": detail_strength,
            "grounding_strength": grounding_strength,
        }

    def _normalized_vote(self, votes: Counter[str], key: str) -> float:
        total = sum(votes.values())
        if total <= 0:
            return 0.0
        return float(votes.get(key, 0.0) / total)

    def _prototype_from_memories(
        self,
        question_sdr: tuple[int, ...],
        matched_memories: list[MemoryTrace],
        weighted_terms: tuple[str, ...],
        limit: int,
    ) -> tuple[int, ...]:
        votes: Counter[int] = Counter()
        for bit in question_sdr:
            votes[int(bit)] += 3
        for term in weighted_terms[:6]:
            term_sdr = self.encoder.encode(self.vectorizer.encode(term))
            for bit in term_sdr:
                votes[int(bit)] += 2
        for memory in matched_memories:
            for bit in memory.semantic_sdr:
                votes[int(bit)] += 1
        top_bits = heapq.nlargest(limit, votes, key=lambda bit: (votes[bit], -bit))
        return tuple(sorted(top_bits))

    def _relation_state(
        self,
        matched_memories: list[MemoryTrace],
        intent_state: dict[str, float],
        focus_prototype_sdr: tuple[int, ...],
        support_prototype_sdr: tuple[int, ...],
    ) -> dict[str, float | tuple[int, ...]]:
        qa_count = sum(1 for memory in matched_memories if memory.record_type == "qa")
        instruction_count = sum(1 for memory in matched_memories if memory.record_type == "instruction")
        explanation_count = sum(1 for memory in matched_memories if memory.record_type == "textbook")
        total = max(1, len(matched_memories))
        definition_strength = min(1.0, (qa_count / total) + (0.5 * intent_state["fact_strength"]))
        procedural_strength = min(1.0, (instruction_count / total) + (0.5 * intent_state["procedural_strength"]))
        contextual_strength = min(1.0, (explanation_count / total) + (0.5 * intent_state["detail_strength"]))
        causal_strength = min(1.0, 0.5 * contextual_strength + 0.5 * intent_state["explanation_strength"])
        relation_votes: Counter[int] = Counter()
        for bit in focus_prototype_sdr:
            relation_votes[int(bit)] += 2
        for bit in support_prototype_sdr:
            relation_votes[int(bit)] += 1
        limit = max(8, min(len(focus_prototype_sdr), len(support_prototype_sdr)) or len(focus_prototype_sdr) or len(support_prototype_sdr))
        relation_top_bits = heapq.nlargest(limit, relation_votes, key=lambda bit: (relation_votes[bit], -bit))
        return {
            "relation_prototype_sdr": tuple(sorted(relation_top_bits)),
            "causal_strength": causal_strength,
            "definition_strength": definition_strength,
            "contextual_strength": contextual_strength,
            "procedural_strength": procedural_strength,
        }

    def _information_weight(self, token: str) -> float:
        if self.documents_seen <= 0:
            return 1.0
        document_frequency = self.term_document_frequency.get(token, 0)
        return 1.0 + math.log1p(self.documents_seen / (1.0 + document_frequency))

    def _is_low_information_token(self, token: str) -> bool:
        if token in FUNCTION_TOKENS:
            return True
        if self.documents_seen < 3:
            return False
        document_frequency = self.term_document_frequency.get(token, 0)
        if document_frequency <= 0:
            return False
        return (document_frequency / self.documents_seen) >= 0.6
