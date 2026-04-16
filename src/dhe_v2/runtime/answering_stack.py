from __future__ import annotations

from pathlib import Path

from ..control.acc_monitor import ACCConflictMonitor
from ..control.basal_ganglia_gate import BasalGangliaGate
from ..cortex.broca import BrocaRegion
from ..core.config import DHEConfig
from ..control.dlpfc_controller import DLPFCController
from ..datasets.data import TrainingRecord, iter_training_records
from ..control.limbic_salience import LimbicSalienceLayer
from ..control.ofc_policy import OFCPolicyLayer
from .renderer import ResponseRenderer
from .scheduler import DHEEngine
from ..adapters.text_adapter import build_text_adapter
from ..core.types import AnswerTrace, MemoryTrace
from ..cortex.wernicke import WernickeRegion


STOPWORDS = {
    "the",
    "a",
    "an",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
    "in",
    "on",
    "of",
    "to",
    "for",
    "and",
    "or",
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
}


class AnsweringStack:
    def __init__(self, config: DHEConfig | None = None) -> None:
        self.config = config or DHEConfig()
        self.vectorizer = build_text_adapter(self.config)
        self.engine = DHEEngine(self.config)
        self.wernicke = WernickeRegion(self.config.controller, self.vectorizer, self.engine.encoder)
        self.broca = BrocaRegion(self.vectorizer, self.engine.encoder)
        self.dlpfc = DLPFCController(self.config.controller, self.vectorizer, self.engine.encoder)
        self.limbic = LimbicSalienceLayer(self.config.controller, self.vectorizer, self.engine.encoder)
        self.ofc = OFCPolicyLayer(self.config.controller, self.vectorizer, self.engine.encoder)
        self.acc = ACCConflictMonitor(self.config.controller, self.vectorizer, self.engine.encoder)
        self.basal_ganglia = BasalGangliaGate(self.config.controller, self.vectorizer, self.engine.encoder)
        self.renderer = ResponseRenderer()
        self.memory_by_tick: dict[int, MemoryTrace] = {}
        self.next_tick = 0

    def ingest_record(self, record: TrainingRecord) -> int:
        vector = self.vectorizer.encode(record.as_training_text())
        semantic_sdr = self.engine.encoder.encode(vector)
        tick = self.next_tick
        self.engine.step(vector, tick)
        self.memory_by_tick[tick] = MemoryTrace(
            tick=tick,
            source_path=record.source_path,
            record_index=record.record_index,
            record_type=record.record_type,
            text=record.text,
            tokens=tuple(self.vectorizer.tokenize(record.text)),
            semantic_sdr=semantic_sdr,
        )
        self.wernicke.learn_memory(self.memory_by_tick[tick])
        self.next_tick += 1
        return tick

    def ingest_dataset(self, root: str | Path, limit: int = 0) -> int:
        ingested = 0
        for record in iter_training_records(root):
            if limit and ingested >= limit:
                break
            self.ingest_record(record)
            ingested += 1
        return ingested

    def answer(self, question: str, top_k: int = 3) -> AnswerTrace:
        wernicke_state = self.wernicke.analyze(question)
        cluster_predictions = {
            cluster.config.cluster_id: cluster.predict() for cluster in self.engine.clusters
        }
        dlpfc_state = self.dlpfc.plan(wernicke_state, cluster_predictions)
        completion = self.engine.complete_input(
            input_sdr=wernicke_state.semantic_context_sdr,
            cluster_predictions=cluster_predictions,
        )
        candidate_count = max(top_k, dlpfc_state.compute_budget.max_memory_items)
        retrieved = self._retrieve_memories(
            question,
            completion.source_event_ticks,
            candidate_count,
            deep_search=not dlpfc_state.compute_budget.skip_deep_recall,
        )
        salience_state = self.limbic.evaluate(wernicke_state, retrieved, completion.source_event_ticks)
        retrieved = self._apply_salience(retrieved, salience_state, candidate_count)

        conflict_state = self.acc.inspect(wernicke_state, retrieved)
        if conflict_state.repair_required and dlpfc_state.compute_budget.allow_repair_loop:
            repair_count = max(candidate_count + 1, self.config.controller.detailed_memory_items)
            retrieved = self._retrieve_memories(
                question,
                completion.source_event_ticks,
                repair_count,
                deep_search=True,
            )
            salience_state = self.limbic.evaluate(wernicke_state, retrieved, completion.source_event_ticks)
            retrieved = self._apply_salience(retrieved, salience_state, repair_count)
            conflict_state = self.acc.inspect(wernicke_state, retrieved)

        ofc_policy_state = self.ofc.decide(
            wernicke_state,
            grounded_memory_count=len(retrieved),
            conflict_score=conflict_state.conflict_score,
        )
        candidates = self._broca_candidates(wernicke_state, retrieved, ofc_policy_state.verbosity_bias)
        broca_state, gate_decision = self.basal_ganglia.select(candidates, ofc_policy_state)
        conflict_state = self.acc.inspect(wernicke_state, retrieved, broca_state)
        output_text = self.renderer.render(
            wernicke_state,
            broca_state,
            ofc_policy_state,
            conflict_state,
        )
        return AnswerTrace(
            question=question,
            wernicke_state=wernicke_state,
            dlpfc_state=dlpfc_state,
            salience_state=salience_state,
            ofc_policy_state=ofc_policy_state,
            conflict_state=conflict_state,
            gate_decision=gate_decision,
            broca_state=broca_state,
            retrieved_ticks=tuple(memory.tick for memory in retrieved),
            retrieved_texts=tuple(memory.text for memory in retrieved),
            output_text=output_text,
        )

    def _retrieve_memories(
        self,
        question: str,
        source_ticks: tuple[int, ...],
        top_k: int,
        deep_search: bool,
    ) -> list[MemoryTrace]:
        question_tokens = {
            token for token in self.vectorizer.tokenize(question) if token not in STOPWORDS and len(token) > 2
        }
        selected: list[MemoryTrace] = []
        seen: set[int] = set()
        score_cache: dict[int, tuple[int, int, int, int]] = {}

        def score(memory: MemoryTrace) -> tuple[int, int, int, int]:
            cached = score_cache.get(memory.tick)
            if cached is None:
                cached = self._memory_score(question_tokens, memory, source_ticks)
                score_cache[memory.tick] = cached
            return cached

        for tick in source_ticks:
            memory = self.memory_by_tick.get(tick)
            if memory is None:
                continue
            if score(memory)[0] <= 0:
                continue
            selected.append(memory)
            seen.add(memory.tick)
            if len(selected) >= top_k:
                return selected

        if not deep_search:
            return selected

        ranked = sorted(
            self.memory_by_tick.values(),
            key=score,
            reverse=True,
        )
        for memory in ranked:
            if memory.tick in seen:
                continue
            if score(memory)[0] <= 0 and selected:
                continue
            selected.append(memory)
            seen.add(memory.tick)
            if len(selected) >= top_k:
                break

        return selected

    def _memory_score(
        self,
        question_tokens: set[str],
        memory: MemoryTrace,
        source_ticks: tuple[int, ...],
    ) -> tuple[int, int, int, int]:
        memory_tokens = {token for token in memory.tokens if token not in STOPWORDS and len(token) > 2}
        overlap = len(question_tokens & memory_tokens)
        qa_bonus = 1 if memory.record_type == "qa" and overlap > 0 else 0
        source_bonus = 1 if memory.tick in source_ticks else 0
        return (overlap, qa_bonus, source_bonus, memory.tick)

    def _apply_salience(
        self,
        memories: list[MemoryTrace],
        salience_state,
        limit: int,
    ) -> list[MemoryTrace]:
        weight_map = {tick: weight for tick, weight in salience_state.memory_weights}
        ranked = sorted(
            memories,
            key=lambda memory: (weight_map.get(memory.tick, 0.0), memory.tick),
            reverse=True,
        )
        return ranked[:limit]

    def _broca_candidates(
        self,
        wernicke_state,
        retrieved: list[MemoryTrace],
        verbosity_bias: str,
    ) -> tuple:
        candidate_counts = (2, 1) if verbosity_bias == "detailed" else (1, 2)
        tone = "careful" if verbosity_bias == "balanced" else "neutral"
        candidates = [
            self.broca.formulate(
                wernicke_state,
                retrieved,
                sentence_count_override=sentence_count,
                tone_override=tone,
            )
            for sentence_count in candidate_counts
        ]
        return tuple(candidates)
