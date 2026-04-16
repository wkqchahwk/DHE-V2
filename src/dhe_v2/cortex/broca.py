from __future__ import annotations

from collections import Counter
import heapq

from ..adapters.text_adapter import TextEmbeddingAdapter
from ..core.types import BrocaState, LexicalPlan, MemoryTrace, MessagePlan, SyntaxFrame, WernickeState
from .htm import overlap_ratio


class BrocaRegion:
    def __init__(self, vectorizer: TextEmbeddingAdapter, encoder) -> None:
        self.vectorizer = vectorizer
        self.encoder = encoder

    def formulate(
        self,
        wernicke_state: WernickeState,
        retrieved_memories: list[MemoryTrace],
        sentence_count_override: int | None = None,
        tone_override: str | None = None,
    ) -> BrocaState:
        message_prototype_sdr = self._compose_message_prototype(wernicke_state, retrieved_memories)
        central_claim = self._central_claim(retrieved_memories, wernicke_state, message_prototype_sdr)
        central_claim = self._contextualize_claim(central_claim, wernicke_state)
        support_points = self._support_points(retrieved_memories, central_claim, message_prototype_sdr)
        message_plan = MessagePlan(
            communicative_goal="answer_question",
            central_claim=central_claim,
            support_points=support_points,
            response_mode=self._response_mode(wernicke_state),
        )
        sentence_count = (
            sentence_count_override
            if sentence_count_override is not None
            else (1 if wernicke_state.query_constraints.detail_strength < 0.55 else 2)
        )
        syntax_frame = SyntaxFrame(
            frame_type="declarative_explanatory"
            if self._response_mode(wernicke_state) == "explanation"
            else "declarative_fact",
            sentence_count=max(1, sentence_count),
            connective="because" if wernicke_state.concept_graph.causal_strength >= 0.5 else "and",
            closing_style="informative",
        )
        selected_terms = self._select_terms(wernicke_state, retrieved_memories, message_prototype_sdr)
        lexical_plan = LexicalPlan(
            selected_terms=selected_terms,
            style_constraints=("grammatical", "grounded", "non-llm"),
            tone=tone_override or "neutral",
        )

        response_plan_sdr = message_prototype_sdr
        utterance_sdr = self._compose_utterance_prototype(
            message_prototype_sdr,
            retrieved_memories,
            syntax_frame,
        )
        surface_candidates, surface_candidate_sdrs = self._surface_candidates(
            message_plan,
            syntax_frame,
            retrieved_memories,
        )
        surface_units = self._surface_units(message_plan, syntax_frame)
        return BrocaState(
            message_plan=message_plan,
            syntax_frame=syntax_frame,
            lexical_plan=lexical_plan,
            response_plan_sdr=response_plan_sdr,
            utterance_sdr=utterance_sdr,
            surface_sentence_units=surface_units,
            surface_candidates=surface_candidates,
            surface_candidate_sdrs=surface_candidate_sdrs,
        )

    def _central_claim(
        self,
        retrieved_memories: list[MemoryTrace],
        wernicke_state: WernickeState,
        message_prototype_sdr: tuple[int, ...],
    ) -> str:
        if retrieved_memories:
            ranked_memories = self._rank_memories(retrieved_memories, message_prototype_sdr, wernicke_state)
            for memory in ranked_memories:
                qa_answer = self._extract_qa_answer(memory.text)
                if qa_answer:
                    return qa_answer
            return self._first_sentence(ranked_memories[0].text)
        if wernicke_state.concept_graph.focus_terms:
            return f"The key point concerns {' '.join(wernicke_state.concept_graph.focus_terms[:3])}."
        return "The memory system does not have enough grounded evidence to answer yet."

    def _support_points(
        self,
        retrieved_memories: list[MemoryTrace],
        central_claim: str,
        message_prototype_sdr: tuple[int, ...],
    ) -> tuple[str, ...]:
        points = []
        ranked_memories = self._rank_memories(retrieved_memories, message_prototype_sdr, None)
        for memory in ranked_memories:
            sentence = self._first_sentence(memory.text)
            if sentence and sentence != central_claim:
                points.append(sentence)
            if len(points) >= 2:
                break
        return tuple(points[:2])

    def _contextualize_claim(self, claim: str, wernicke_state: WernickeState) -> str:
        lowered = claim.lower()
        phrase_terms = [
            term
            for term in wernicke_state.concept_graph.focus_terms
            if term not in {"dhe", "v2"} and len(term) > 2
        ]
        focus_phrase = " ".join(phrase_terms[:3]).strip()
        if lowered.startswith("it ") and focus_phrase:
            return f"The {focus_phrase} {claim[3:].lstrip()}"
        return claim

    def _response_mode(self, wernicke_state: WernickeState) -> str:
        constraints = wernicke_state.query_constraints
        return (
            "fact"
            if constraints.fact_strength >= max(constraints.explanation_strength, constraints.procedural_strength)
            else "explanation"
        )

    def _compose_message_prototype(
        self,
        wernicke_state: WernickeState,
        retrieved_memories: list[MemoryTrace],
    ) -> tuple[int, ...]:
        votes: Counter[int] = Counter()
        for bit in wernicke_state.concept_graph.focus_prototype_sdr:
            votes[int(bit)] += 5
        for bit in wernicke_state.concept_graph.relation_prototype_sdr:
            votes[int(bit)] += 3
        for bit in wernicke_state.concept_graph.support_prototype_sdr:
            votes[int(bit)] += 2
        for bit in wernicke_state.semantic_context_sdr:
            votes[int(bit)] += 1
        for index, memory in enumerate(retrieved_memories[:3]):
            weight = max(1, 3 - index)
            for bit in memory.semantic_sdr:
                votes[int(bit)] += weight

        limit = self._prototype_limit(wernicke_state, retrieved_memories)
        top_bits = heapq.nlargest(limit, votes, key=lambda bit: (votes[bit], -bit))
        return tuple(sorted(top_bits))

    def _compose_utterance_prototype(
        self,
        message_prototype_sdr: tuple[int, ...],
        retrieved_memories: list[MemoryTrace],
        syntax_frame: SyntaxFrame,
    ) -> tuple[int, ...]:
        votes: Counter[int] = Counter()
        for bit in message_prototype_sdr:
            votes[int(bit)] += 3
        for index, memory in enumerate(retrieved_memories[:2]):
            weight = max(1, 2 - index)
            for bit in memory.semantic_sdr:
                votes[int(bit)] += weight
        limit = max(len(message_prototype_sdr), 8 * syntax_frame.sentence_count)
        top_bits = heapq.nlargest(limit, votes, key=lambda bit: (votes[bit], -bit))
        return tuple(sorted(top_bits))

    def _rank_memories(
        self,
        retrieved_memories: list[MemoryTrace],
        message_prototype_sdr: tuple[int, ...],
        wernicke_state: WernickeState | None,
    ) -> list[MemoryTrace]:
        response_mode = self._response_mode(wernicke_state) if wernicke_state is not None else "explanation"
        ranked = sorted(
            retrieved_memories,
            key=lambda memory: (
                self._memory_alignment(memory, message_prototype_sdr, response_mode),
                memory.tick,
            ),
            reverse=True,
        )
        return ranked

    def _memory_alignment(
        self,
        memory: MemoryTrace,
        message_prototype_sdr: tuple[int, ...],
        response_mode: str,
    ) -> float:
        score = overlap_ratio(memory.semantic_sdr, message_prototype_sdr)
        if response_mode == "fact" and self._extract_qa_answer(memory.text):
            score += 0.35
        if memory.record_type == "textbook":
            score += 0.05
        return score

    def _select_terms(
        self,
        wernicke_state: WernickeState,
        retrieved_memories: list[MemoryTrace],
        message_prototype_sdr: tuple[int, ...],
    ) -> tuple[str, ...]:
        ranked_memories = self._rank_memories(retrieved_memories, message_prototype_sdr, wernicke_state)
        memory_terms = tuple(term for memory in ranked_memories[:2] for term in memory.tokens[:4])
        return tuple(dict.fromkeys(wernicke_state.concept_graph.focus_terms + memory_terms))

    def _prototype_limit(
        self,
        wernicke_state: WernickeState,
        retrieved_memories: list[MemoryTrace],
    ) -> int:
        base = len(wernicke_state.semantic_context_sdr)
        memory_limit = max((len(memory.semantic_sdr) for memory in retrieved_memories[:3]), default=0)
        return max(base, memory_limit, 16)

    def _surface_units(self, message_plan: MessagePlan, syntax_frame: SyntaxFrame) -> tuple[str, ...]:
        units = [message_plan.central_claim]
        if syntax_frame.sentence_count > 1:
            units.extend(message_plan.support_points[: syntax_frame.sentence_count - 1])
        return tuple(unit for unit in units if unit)

    def _surface_candidates(
        self,
        message_plan: MessagePlan,
        syntax_frame: SyntaxFrame,
        retrieved_memories: list[MemoryTrace],
    ) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
        candidates: list[str] = []
        candidates.extend(unit for unit in self._surface_units(message_plan, syntax_frame) if unit)
        candidates.extend(point for point in message_plan.support_points if point)
        for memory in retrieved_memories[:3]:
            qa_answer = self._extract_qa_answer(memory.text)
            if qa_answer:
                candidates.append(qa_answer)
            sentence = self._surface_sentence(memory)
            if sentence:
                candidates.append(sentence)
        deduped = tuple(dict.fromkeys(candidate for candidate in candidates if candidate))
        candidate_sdrs = tuple(
            self.encoder.encode(self.vectorizer.encode(candidate))
            for candidate in deduped
        )
        return deduped, candidate_sdrs

    def _extract_qa_answer(self, text: str) -> str:
        marker = "Answer:"
        if marker not in text:
            return ""
        answer = text.split(marker, 1)[1].strip()
        return answer.rstrip(".") + "." if answer and not answer.endswith(".") else answer

    def _first_sentence(self, text: str) -> str:
        cleaned = text.replace("\n", " ").strip()
        if not cleaned:
            return ""
        for delimiter in (". ", "? ", "! "):
            if delimiter in cleaned:
                sentence = cleaned.split(delimiter, 1)[0].strip()
                return sentence + "."
        return cleaned.rstrip(".") + "."

    def _surface_sentence(self, memory: MemoryTrace) -> str:
        if memory.record_type == "qa":
            return self._extract_qa_answer(memory.text)
        sentence = self._first_sentence(memory.text)
        lowered = sentence.lower()
        if lowered.startswith("question:") or sentence.endswith("?"):
            return ""
        return sentence
