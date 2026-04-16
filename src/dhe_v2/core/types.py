from dataclasses import dataclass


SDRArray = tuple[int, ...]


@dataclass(slots=True)
class ClusterSignal:
    cluster_id: int
    sdr: SDRArray
    predicted_sdr: SDRArray
    surprise: float
    novelty: float
    persistence: float
    priority: float = 0.0


@dataclass(slots=True)
class TickMetrics:
    tick: int
    phase_tag: int
    active_bits: int
    workspace_bits: int
    surprise_mean: float
    replay_size: int
    active_clusters: int = 0
    completed_bits: int = 0
    recalled_patterns: int = 0
    matched_clone_id: int = -1
    hippocampal_pressure: float = 0.0
    sleep_requested: bool = False
    sleep_request_reason: str = "none"
    auto_sleep_triggered: bool = False
    sleep_notification: str = ""


@dataclass(slots=True)
class HippocampalPressure:
    pressure_score: float
    clone_load_mean: float
    clone_load_peak: float
    clone_creation_rate: float
    collision_rate: float
    saturation_rate: float
    forced_reuse_rate: float
    should_request_sleep: bool
    separation_exhausted: bool
    dominant_signal: str


@dataclass(slots=True)
class CompletionResult:
    completed_sdr: SDRArray
    matched_clone_id: int | None
    recalled_pattern_ids: tuple[int, ...]
    source_event_ticks: tuple[int, ...]


@dataclass(slots=True)
class SleepMetrics:
    replay_sequences: int
    replay_transitions: int
    pattern_passes: int
    mean_reservoir_norm: float
    pruned_transitions: int = 0
    strengthened_edges: int = 0
    pruned_clones: int = 0
    pruned_patterns: int = 0
    updated_gate_floor: float = 0.0


@dataclass(slots=True)
class ReplayEvent:
    tick: int
    phase_tag: int
    input_sdr: SDRArray
    workspace_sdr: SDRArray
    reservoir_norm: float
    surprise_mean: float
    event_id: int = -1
    clone_id: int | None = None
    completed_sdr: SDRArray = ()
    recalled_pattern_ids: tuple[int, ...] = ()


@dataclass(slots=True)
class QueryConstraints:
    fact_strength: float
    explanation_strength: float
    procedural_strength: float
    detail_strength: float
    grounding_strength: float


@dataclass(slots=True)
class ConceptGraph:
    focus_terms: tuple[str, ...]
    support_terms: tuple[str, ...]
    focus_prototype_sdr: SDRArray
    support_prototype_sdr: SDRArray
    relation_prototype_sdr: SDRArray
    causal_strength: float
    definition_strength: float
    contextual_strength: float
    procedural_strength: float


@dataclass(slots=True)
class MessagePlan:
    communicative_goal: str
    central_claim: str
    support_points: tuple[str, ...]
    response_mode: str


@dataclass(slots=True)
class SyntaxFrame:
    frame_type: str
    sentence_count: int
    connective: str
    closing_style: str


@dataclass(slots=True)
class LexicalPlan:
    selected_terms: tuple[str, ...]
    style_constraints: tuple[str, ...]
    tone: str


@dataclass(slots=True)
class WernickeState:
    intent_sdr: SDRArray
    semantic_context_sdr: SDRArray
    query_constraints: QueryConstraints
    concept_graph: ConceptGraph
    message_seed: str


@dataclass(slots=True)
class RegionTelemetry:
    region_name: str
    active_sdr: SDRArray
    predicted_sdr: SDRArray
    prediction_confidence: float
    mean_surprise: float
    burst_rate: float
    active_cluster_ids: tuple[int, ...]


@dataclass(slots=True)
class ComputeBudgetPolicy:
    mode: str
    prediction_confidence: float
    reuse_predicted_parse: bool
    skip_deep_recall: bool
    max_memory_items: int
    allow_repair_loop: bool


@dataclass(slots=True)
class DLPFCState:
    goal_state: str
    active_subtasks: tuple[str, ...]
    compute_budget: ComputeBudgetPolicy
    region_telemetry: RegionTelemetry


@dataclass(slots=True)
class OFCPolicyState:
    response_policy: str
    verbosity_bias: str
    safety_gate: str
    uncertainty_style: str
    region_telemetry: RegionTelemetry


@dataclass(slots=True)
class ConflictState:
    conflict_score: float
    semantic_conflict: float
    recall_mismatch: float
    syntax_conflict: float
    repair_required: bool
    region_telemetry: RegionTelemetry


@dataclass(slots=True)
class GateDecision:
    selected_plan_index: int
    suppressed_plan_indices: tuple[int, ...]
    selection_confidence: float
    gate_mode: str
    region_telemetry: RegionTelemetry


@dataclass(slots=True)
class SalienceState:
    focus_targets: tuple[str, ...]
    memory_weights: tuple[tuple[int, float], ...]
    recall_bias: str
    region_telemetry: RegionTelemetry


@dataclass(slots=True)
class BrocaState:
    message_plan: MessagePlan
    syntax_frame: SyntaxFrame
    lexical_plan: LexicalPlan
    response_plan_sdr: SDRArray
    utterance_sdr: SDRArray
    surface_sentence_units: tuple[str, ...]
    surface_candidates: tuple[str, ...]
    surface_candidate_sdrs: tuple[SDRArray, ...]


@dataclass(slots=True)
class MemoryTrace:
    tick: int
    source_path: str
    record_index: int
    record_type: str
    text: str
    tokens: tuple[str, ...]
    semantic_sdr: SDRArray


@dataclass(slots=True)
class AnswerTrace:
    question: str
    wernicke_state: WernickeState
    dlpfc_state: DLPFCState
    salience_state: SalienceState
    ofc_policy_state: OFCPolicyState
    conflict_state: ConflictState
    gate_decision: GateDecision
    broca_state: BrocaState
    retrieved_ticks: tuple[int, ...]
    retrieved_texts: tuple[str, ...]
    output_text: str
