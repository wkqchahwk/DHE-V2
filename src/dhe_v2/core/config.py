from dataclasses import dataclass, field


@dataclass(slots=True)
class EncoderConfig:
    input_dim: int = 64
    sdr_size: int = 2048
    active_ratio: float = 0.015
    seed: int = 7
    sparse_input_threshold: float = 0.0
    backend: str = "auto"

    @property
    def active_bits(self) -> int:
        return max(1, int(self.sdr_size * self.active_ratio))


@dataclass(slots=True)
class ClusterConfig:
    cluster_id: int
    permanence_decay: float = 0.995
    learning_rate: float = 1.0
    prediction_top_k: int = 16
    sleep_prune_threshold: float = 0.05
    sleep_max_transitions_per_bit: int = 64
    cells_per_column: int = 8
    activation_threshold: int = 3
    min_threshold: int = 1
    initial_permanence: float = 0.24
    connected_permanence: float = 0.5
    permanence_increment: float = 0.08
    permanence_decrement: float = 0.02
    predicted_segment_decrement: float = 0.01
    max_segments_per_cell: int = 8
    max_synapses_per_segment: int = 24


@dataclass(slots=True)
class SGWConfig:
    broadcast_slots: int = 3
    novelty_weight: float = 0.35
    surprise_weight: float = 0.5
    persistence_weight: float = 0.15
    history_size: int = 8
    gate_floor: float = 0.0
    sleep_floor_lr: float = 0.1


@dataclass(slots=True)
class ESNConfig:
    input_dim: int = 2048
    reservoir_dim: int = 128
    spectral_scale: float = 0.85
    leak_rate: float = 0.25
    recurrent_fan_in: int = 24
    ip_gain_lr: float = 0.01
    ip_bias_lr: float = 0.005
    target_mean: float = 0.0
    seed: int = 11
    backend: str = "auto"
    sleep_prune_threshold: float = 0.015
    sleep_strengthen_scale: float = 0.05
    sleep_rewire_scale: float = 0.025


@dataclass(slots=True)
class HippocampusConfig:
    capacity: int = 256
    replay_length: int = 6
    sleep_sequence_count: int = 4
    sleep_pattern_count: int = 4
    sleep_replay_weight: float = 1.25
    sleep_pattern_weight: float = 0.75
    observation_anchor_bits: int = 8
    workspace_anchor_bits: int = 4
    max_clones_per_anchor: int = 4
    input_posting_bits: int = 16
    workspace_posting_bits: int = 8
    candidate_pool_size: int = 24
    separation_input_weight: float = 0.35
    separation_context_weight: float = 0.45
    separation_transition_weight: float = 0.20
    separation_threshold: float = 0.25
    completion_candidates: int = 6
    indexed_recent_events: int = 24
    completion_cue_weight: float = 3.0
    completion_clone_weight: float = 2.5
    completion_event_weight: float = 2.0
    completion_cluster_weight: float = 1.25
    completion_pattern_weight: float = 1.5
    long_term_support_threshold: int = 3
    long_term_max_patterns: int = 32
    clone_prune_visits: int = 1
    pattern_prune_support: int = 1
    pressure_window: int = 32
    sleep_request_threshold: float = 0.65
    pressure_clone_load_weight: float = 0.20
    pressure_creation_weight: float = 0.20
    pressure_collision_weight: float = 0.20
    pressure_saturation_weight: float = 0.20
    pressure_forced_reuse_weight: float = 0.20


@dataclass(slots=True)
class SchedulerConfig:
    phase_buckets: int = 4
    completion_skip_threshold: float = 0.85
    min_active_clusters: int = 2
    dormant_recheck_interval: int = 8
    surprise_wake_threshold: float = 0.35
    auto_sleep_on_exhaustion: bool = True
    auto_sleep_cooldown_ticks: int = 8


@dataclass(slots=True)
class TextAdapterConfig:
    backend: str = "llama32"
    fallback_backend: str = "hashed"
    allow_fallback: bool = True
    model_id: str = "meta-llama/Llama-3.2-1B"
    local_model_path: str = ""
    max_length: int = 512
    device: str = "auto"


@dataclass(slots=True)
class ControllerConfig:
    fast_path_threshold: float = 0.12
    conflict_threshold: float = 0.35
    concise_memory_items: int = 2
    detailed_memory_items: int = 4
    recall_bias_boost: float = 0.35
    detailed_bias_bonus: float = 0.15
    region_cluster_count: int = 4
    region_prediction_top_k: int = 12
    region_surprise_threshold: float = 0.45


@dataclass(slots=True)
class DHEConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    clusters: tuple[ClusterConfig, ...] = field(
        default_factory=lambda: tuple(ClusterConfig(cluster_id=index) for index in range(8))
    )
    sgw: SGWConfig = field(default_factory=SGWConfig)
    esn: ESNConfig = field(default_factory=ESNConfig)
    hippocampus: HippocampusConfig = field(default_factory=HippocampusConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    text_adapter: TextAdapterConfig = field(default_factory=TextAdapterConfig)
