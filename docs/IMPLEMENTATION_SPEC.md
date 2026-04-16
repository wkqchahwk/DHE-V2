# DHE-v2 Implementation Spec v0.1

## 1. Design goal

DHE-v2 is an event-timed architecture for non-backprop sequence memory. The implementation target is not a faithful biological simulator. The target is a stable computational system inspired by cortex-thalamus-hippocampus organization.

The first implementation objective is to make the following properties testable:

- temporal continuity learning without backpropagation
- sparse global gating under uncertainty
- replay-based consolidation
- resilience under missing or noisy inputs

## 2. Core implementation constraints

### 2.1 Global time contract

Every module must update on the same discrete `tick`.

Each tick is divided into these ordered phases:

1. `sense`: read dense input or replay event
2. `encode`: convert dense vector into SDR
3. `local_predict`: each cortical cluster predicts the next SDR support
4. `gate`: compute local surprise and candidate SGW messages
5. `broadcast`: SGW emits a sparse global context
6. `route`: white matter transforms context for long-range modulation
7. `commit`: local modules update permanence and transition statistics
8. `store`: hippocampus records `(tick, phase_tag, input_sdr, context_sdr, metrics)`

No module is allowed to read a state that another module will write later in the same phase.

### 2.2 SDR contract

All symbolic traffic between modules uses the same SDR contract.

- SDR length: fixed, configurable, default `2048`
- target activity: fixed, default `1.5%`
- representation: sorted unique integer indices
- optional metadata:
  - `phase_tag`: integer cycle or oscillatory bucket
  - `confidence`: scalar in `[0, 1]`
  - `source_id`: cluster or module id

This contract is more important than the internal details of any one module.

### 2.3 Learning responsibility split

- Encoder:
  - preserves semantic neighborhoods while enforcing sparsity
  - does not own long-term sequence memory
- Local HTM cluster:
  - learns temporal adjacency and local prediction support
  - updates local transition permanence online
- SGW:
  - prioritizes globally relevant signals
  - does not memorize full sequences
- White matter / IP-ESN:
  - maintains transient long-range dynamics
  - adapts activation statistics via intrinsic plasticity
- Hippocampus:
  - stores event traces for replay
  - drives offline consolidation, not real-time routing

## 3. Module definitions

### 3.1 Universal dense-to-SDR encoder

Input:

- dense vector from any upstream model

Output:

- SDR with stable cardinality

Reference MVP implementation:

- normalize dense vector
- project into SDR space using a fixed random matrix
- select active indices with deterministic top-k

Later optimization path:

- replace top-k with approximate sparse kernels
- migrate projection and selection to Triton or CUDA

Success metrics:

- stable active bit count
- low collision rate across unrelated inputs
- neighborhood preservation under small input perturbations

### 3.2 Local cortical clusters

Each cluster is a bounded temporal memory unit with:

- recent activity trace
- transition counts or permanence-like weights
- prediction head that estimates next active support

MVP behavior:

- observe current SDR
- compare against previous SDR state
- predict likely future active bits from learned transitions
- compute surprise from prediction miss

### 3.3 Sparse global workspace (thalamus)

SGW receives candidate messages from cortical clusters and assigns a priority score:

`priority = a * surprise + b * novelty + c * persistence`

Where:

- surprise: local prediction error
- novelty: distance from recent workspace history
- persistence: whether the signal remains important across ticks

The workspace broadcasts only the top messages converted back into a compact SDR context.

### 3.4 White matter (IP-ESN)

The ESN serves as a dynamical routing layer for context integration.

MVP state:

- recurrent reservoir state
- input weights
- recurrent weights
- intrinsic plasticity parameters (`gain`, `bias`)

MVP update:

- apply leaky reservoir update
- adjust `gain` and `bias` toward target mean activity

Later extension:

- attach readout training during sleep replay
- add structural pruning and path strengthening

### 3.5 Hippocampus and sleep replay

Realtime:

- append each committed event to a replay buffer

Offline:

- sample temporally coherent subsequences
- re-run them through clusters and routing modules
- reinforce stable transitions
- prune low-value edges

Replay storage format:

- `tick`
- `phase_tag`
- `input_sdr`
- `global_context_sdr`
- `white_matter_state_summary`
- local surprise metrics

## 4. MVP scope

The initial prototype intentionally excludes:

- multimodal production models
- large-scale distributed training
- real synapse growth rules from neuroscience literature
- exact cortical firing order taken from external biological models

Instead, the MVP proves the software contract with synthetic sequence data.

## 5. Evaluation plan

### 5.1 Task family

Start with one-dimensional symbolic or text-like sequences with:

- repeated motifs
- context-dependent continuations
- missing-token corruption
- burst noise

### 5.2 Metrics

- next-step support overlap
- reconstruction of masked SDR bits
- workspace sparsity
- replay benefit after sleep phase
- ESN activity stability

### 5.3 Failure signatures

- SGW saturated every tick
- HTM surprise never decreases
- ESN state collapses to zero or explodes
- replay improves memorization but harms generalization

## 6. Near-term build plan

### Stage 1

- implement encoder, cluster, SGW, ESN, hippocampus, scheduler
- run end-to-end synthetic demo

### Stage 2

- add masked-input reconstruction
- measure replay gains

### Stage 3

- swap encoder backend for real dense embeddings
- benchmark approximate sparse kernels

## 7. Open research questions

- how to encode phase explicitly inside SDR traffic
- how many clusters can share one SGW before interference dominates
- whether white matter should route only workspace context or also local prediction residuals
- whether sleep consolidation should update only local permanence or also SGW thresholds
