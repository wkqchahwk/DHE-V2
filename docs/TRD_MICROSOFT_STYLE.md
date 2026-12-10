# Technical Requirements Document

## Document Control

| Field | Value |
| --- | --- |
| Document Title | DHE-v2 Technical Requirements Document |
| Project Name | DHE-v2 |
| Version | v0.1 |
| Status | Draft |
| Owner | Daniel / Project DHE-v2 |
| Primary Audience | Research Engineering, Systems Engineering, Applied AI |
| Last Updated | 2026-04-15 |
| Related Documents | `docs/IMPLEMENTATION_SPEC.md`, `docs/DATA_PIPELINE.md`, `README.md` |

## 1. Executive Summary

DHE-v2 is a non-backprop cognitive architecture that combines local time-series prediction in the human neocortex with thalamus-based global gating. The system joins multiple HTM-based cortical modules, a thalamic module acting as a Sparse Global Workspace (SGW), IP-ESN white matter for long-range transmission, and a hippocampus module driven by sleep replay, in order to predict, reconstruct, and integrate context over continuous time-series data.

The purpose of this document is to turn a research idea into an implementation contract. It pins down time synchronisation, the SDR interface, data ingestion rules, the split of learning responsibility, and system performance limits, so that development from MVP to the scaling phase follows one consistent standard.

## 2. Problem Statement

Existing large deep learning systems are highly expressive but carry the following limits.

- Local pattern memory for continuous time series and global context integration are over-coupled inside a single weight space.
- The learning process depends heavily on backpropagation and large-batch updates.
- Structural resilience to missing input, noise, and asynchronous events is limited.
- Long-term memory consolidation is not separated from the real-time processing path.

DHE-v2 proposes an architecture that explicitly separates `local prediction`, `global gating`, `dynamic long-range routing`, and `sleep-replay-based consolidation` in order to address these problems.

## 3. Goals

- Implement a prototype capable of learning time-series continuity without backpropagation.
- Use sparse distributed representations (SDR) as the common interface across all modules.
- Implement thalamus-SGW global gating driven by prediction error and importance.
- Separate an offline consolidation path through hippocampal replay.
- Achieve higher resilience than a baseline under missing input and noise.
- Complete an MVP that is runnable on a single GPU environment first.

## 4. Non-Goals

- A biologically complete simulation of cortical circuits
- Multi-GPU distributed training in the first version
- Full multimodal production encoder integration in the first version
- Latency optimisation at the level of a real-time service deployment
- Precision modelling that fully reproduces the firing order of external biological models

## 5. Scope

### In Scope

- Dense-to-SDR encoder
- HTM-based local cortical clusters
- Sparse Global Workspace based thalamic gating
- IP-ESN based white matter dynamics
- Hippocampal replay buffer and sleep consolidation loop
- Text-centred data ingestion and validation pipeline
- MVP evaluation on synthetic sequences and text-like corpora

### Out of Scope

- Full integration of video and audio production models
- Large-scale distributed infrastructure automation
- GUI-based research tooling
- A finished model serving API and operations monitoring platform

## 6. Assumptions

- Initial training and experiments assume a single A100 GPU on Google Colab.
- The MVP targets text data first.
- The upper dense encoder is replaceable in later stages; for now, hashed text vectorisation and synthetic input are acceptable substitutes.
- The primary risk of the system is not accuracy but `timing consistency` and `interface stability between modules`.

## 7. Users and Primary Scenarios

### Primary Users

- Research engineers
- Neurosymbolic and non-backprop learning researchers
- Teams prototyping high-performance AI systems

### Primary Scenarios

- Train a time-series memory model on textbook-style documents and question-answering data.
- Perform context-driven reconstruction when part of the input is lost.
- Measure prediction stability and surprise reduction after sleep replay.
- Diagnose failure patterns early, such as SGW saturation, ESN runaway, and replay collapse.

## 8. Functional Requirements

### FR-1. Common Time Contract

- The system must use one common discrete tick for every module.
- Each tick must guarantee the following order.
  1. `sense`
  2. `encode`
  3. `local_predict`
  4. `gate`
  5. `broadcast`
  6. `route`
  7. `commit`
  8. `store`
- Within the same tick, an earlier phase must not read state that a later phase writes.

### FR-2. Common SDR Interface

- All symbolic communication between modules must be expressed as SDR.
- The default SDR specification is as follows.

| Property | Requirement |
| --- | --- |
| Length | 2048 by default, configurable |
| Activity | 1.5% by default, configurable |
| Representation | ascending sorted unique integer indices |
| Optional Metadata | `phase_tag`, `confidence`, `source_id` |

### FR-3. Universal Encoder

- The system must convert dense vectors into SDR.
- The initial implementation must work with deterministic projection plus top-k selection.
- A later implementation must be replaceable with a Triton/CUDA based approximate sparse kernel.
- The encoder must preserve semantic proximity as far as possible, but must not own long-term time-series memory itself.

### FR-4. Local Cortical Clusters

- Each cluster must predict the next active bits by referencing the previous SDR state.
- Each cluster must update permanence or transition statistics online.
- Each cluster must produce at least the following metrics.
  - local prediction
  - surprise
  - novelty
  - persistence proxy

### FR-5. Thalamic Sparse Global Workspace

- SGW must take per-cluster candidate signals as input and compute priorities.
- The priority computation must include at least the following factors.
  - surprise
  - novelty
  - persistence
- SGW must select only the top N messages and broadcast them as a global context SDR.
- SGW must be able to track recent history in order to compute novelty.

### FR-6. White Matter Routing

- The white matter module must take the SGW context as input and produce a long-range modulation state.
- The MVP implementation must use an ESN reservoir with intrinsic plasticity.
- Intrinsic plasticity must update gain and bias against a target activity.

### FR-7. Hippocampal Replay

- The system must store a replay event at the end of each tick.
- A replay event must contain at least the following information.
  - tick
  - phase_tag
  - input_sdr
  - workspace_sdr
  - white_matter_state summary
  - surprise metrics
- During the sleep stage, temporally coherent subsequences must be replayable.

### FR-8. Dataset Ingestion

- The system must accept the following text file formats as training input.
  - `.txt`
  - `.md`
  - `.json`
  - `.jsonl`
  - `.csv`
  - `.tsv`
- The system must support the following schemas.
  - textbook-style: `text`, `content`, `body`
  - QA-style: `question` + `answer`
  - instruction-style: `instruction` + `output`
- The system must generate a validation report before training.

## 9. Non-Functional Requirements

### NFR-1. Determinism

- Results must be reproducible with the same seed, input, and configuration.

### NFR-2. Performance

- The MVP must run as a single Python process.
- Unnecessary `list of list` structures and dense mask creation must be minimised.
- SDR and context routing must be implemented in a sparse-friendly way.
- The design must be convertible to a flat memory layout for later GPU acceleration.

### NFR-3. Reliability

- Data ingestion must check UTF-8 encoding, schema, empty records, and very short records.
- Failure signatures must be exposed through logging or measurable metrics.

### NFR-4. Extensibility

- The encoder backend must be replaceable with text, video, or audio dense models.
- White matter must be extensible for structural plasticity experiments.
- Replay logic must accommodate consolidation policies beyond permanence updates.

### NFR-5. Observability

- At minimum the following metrics must be recordable during experiments.
  - mean surprise
  - workspace sparsity
  - replay buffer size
  - reservoir norm/stability
  - masked reconstruction score

## 10. Architecture Overview

```mermaid
flowchart LR
    A["Dense Input / Text Record"] --> B["Universal Encoder"]
    B --> C["Local HTM Clusters"]
    C --> D["Thalamus / SGW"]
    D --> E["White Matter IP-ESN"]
    E --> C
    C --> F["Commit Learning"]
    D --> F
    E --> F
    F --> G["Hippocampus Replay Buffer"]
    G --> H["Sleep Consolidation"]
    H --> C
    H --> E
```

## 11. Component Requirements

### 11.1 Encoder

| Item | Requirement |
| --- | --- |
| Input | Dense vector |
| Output | SDR |
| Cardinality | Stable top-k activation |
| Replaceability | Must support backend swap |
| Optimization Path | Triton/CUDA sparse kernel |

### 11.2 Local HTM Cluster

| Item | Requirement |
| --- | --- |
| Memory | Recent state + transition statistics |
| Output | Prediction and surprise |
| Learning | Online permanence/transition update |
| Failure Mode | Surprise saturation, no convergence |

### 11.3 SGW

| Item | Requirement |
| --- | --- |
| Input | Cluster candidate signals |
| Policy | Surprise + novelty + persistence |
| Output | Broadcast SDR |
| Constraint | Top-N sparse selection |

### 11.4 IP-ESN White Matter

| Item | Requirement |
| --- | --- |
| Input | Workspace SDR |
| State | Reservoir, gain, bias |
| Update | Leaky reservoir + intrinsic plasticity |
| Constraint | Must remain stable under repeated sequence input |

### 11.5 Hippocampus

| Item | Requirement |
| --- | --- |
| Role | Event trace capture and replay |
| Storage | Tick-ordered replay events |
| Offline Mode | Sleep consolidation |
| Constraint | Replay must preserve temporal ordering via phase tag |

## 12. Data Requirements

### Training Data Categories

- Long-form textbook and lecture-note text
- Question-answering style knowledge data
- Mixed instruction data

### Data Quality Requirements

- UTF-8 encoding
- No empty records
- Compliance with supported schemas
- Excessively short records are flagged as warnings
- JSON/JSONL/CSV/TSV must use the documented field names

### Data Storage Requirements

- Input data lives under `data/inbox` in per-type directories.
- Validation results are written to `data/reports/latest_validation.json`.
- Replay memory must be migratable to a vector DB or disk-backed storage later.

## 13. Performance and Capacity Targets

### MVP Targets

| Metric | Target |
| --- | --- |
| SDR size | 2048 |
| Active ratio | about 1.5% |
| Cluster count | 8-32 from MVP experiments |
| Reservoir dim | 96-128 from MVP experiments |
| Environment | Single A100 or local CPU validation |
| Data Path | Streaming text ingestion |

### Capacity Assumptions

- The initial version validates stability on a limited number of clusters rather than thousands of HTM modules.
- Before large-scale expansion, timing synchronisation and gating stability matter more than accuracy.

## 14. Evaluation and Success Criteria

### Success Metrics

- improved next-step support overlap
- reduced mean surprise
- improved masked input reconstruction
- performance retention or improvement after replay
- maintained workspace sparsity
- maintained ESN state stability

### Minimum MVP Exit Criteria

- The end-to-end tick loop runs stably on synthetic or text-like input.
- Data validation and training ingestion work correctly.
- The replay buffer preserves tick order.
- SGW does not saturate on any tick.
- ESN state is maintained without collapse or divergence.

## 15. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Phase mismatch between modules | The whole system collapses into a noise amplifier | strict tick contract, phase ordering, replay phase tag preservation |
| SGW saturation | Global context loses meaning | top-N gating, novelty weighting, persistence control |
| Encoder collision | Degraded semantic preservation | larger SDR size, better projection kernel, collision metrics |
| ESN instability | Routing path disabled or runaway | leak rate/gain clipping/target activity constraints |
| Replay overfitting | Degraded generalisation | temporally coherent replay, offline-only consolidation, held-out checks |
| Data schema drift | Unstable training quality | preflight validation, schema normalisation, report artefacts |

## 16. Dependencies

- Python 3.10+
- C++20 for future high-performance kernels
- Triton/CUDA for future sparse acceleration
- optional vector DB such as Qdrant or Milvus for extended replay memory
- optional experiment tracking such as Weights & Biases

## 17. Security and Compliance Considerations

- This MVP assumes processing of public or user-provided text files in a local or Colab environment.
- When sensitive data is used, data egress must be prevented, storage location controlled, and validation artefacts managed.
- When a vector DB is introduced later, a data retention policy and access control must be defined separately.

## 18. Testing Strategy

### Unit Tests

- encoder cardinality and shape checks
- dataset validation rules
- replay buffer storage invariants
- SGW gating invariants

### Integration Tests

- demo loop end-to-end execution
- text dataset ingestion to engine pipeline
- replay storage after training steps

### Experimental Tests

- masked token corruption recovery
- noise injection robustness
- replay on/off ablation
- SGW weight ablation

## 19. Milestones

| Milestone | Description | Exit Criteria |
| --- | --- | --- |
| M1 | MVP core runtime | encoder, HTM, SGW, ESN, hippocampus, scheduler integrated |
| M2 | Data pipeline | textbook/QA/mixed ingestion and validation operational |
| M3 | Reconstruction experiments | masked input restoration metrics available |
| M4 | Sleep consolidation | replay-driven update loop measurable |
| M5 | Performance optimization | sparse kernels or accelerated backend benchmarked |
| M6 | Multimodal extension | real dense embedding adapter integrated |

## 20. Open Questions

- Should phase information be carried inside SDR bits or kept as metadata?
- On what basis should the number of SGW broadcast slots be adjusted dynamically?
- Should white matter route context only, or include a residual signal?
- Should sleep consolidation also adjust SGW thresholds beyond HTM permanence?
- How should semantic drift be measured once a real dense encoder is connected?

## 21. Decision Log

| Date | Decision |
| --- | --- |
| 2026-04-15 | The MVP prioritises a text-centred single-node implementation. |
| 2026-04-15 | The whole system follows a strict tick-based update contract. |
| 2026-04-15 | Data ingestion defaults to a validation-first workflow. |
| 2026-04-15 | Internal representation prefers a sparse-friendly flat layout. |

## 22. Appendix

### Related Repository Paths

- `docs/IMPLEMENTATION_SPEC.md`
- `docs/DATA_PIPELINE.md`
- `src/dhe_v2/runtime/scheduler.py`
- `src/dhe_v2/adapters/encoder.py`
- `src/dhe_v2/memory/white_matter.py`
- `src/dhe_v2/datasets/data.py`
- `src/dhe_v2/cli/train_text.py`
- `src/dhe_v2/cli/validate_data.py`

### Recommended Next Step

Once this TRD is approved, continue immediately with:

1. define the reconstruction benchmark
2. specify the sleep consolidation update rule
3. connect the dense encoder adapter to a real embedding backend
