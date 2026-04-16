# DHE-v2

Project DHE-v2 is a research-oriented prototype for a hierarchical temporal memory architecture that combines:

- local HTM-style cortical clusters
- a thalamic sparse global workspace (SGW)
- IP-ESN white matter routing
- hippocampal replay for non-backprop sleep consolidation

This repository starts with a runnable Python MVP that favors explicit timing, clean interfaces, and measurable behavior over biological completeness.

## Current Architecture

```text
+-----------------------------------------------------------------------------------+
| DHE-v2: HTM-First Predictive Cognitive Architecture                               |
+-----------------------------------------------------------------------------------+

  [Text / File Input]
          |
          v
  +---------------------------+
  | Text Embedding Backend    |
  | - LLaMA 3.2 (preferred)   |
  | - Hashed fallback         |
  +---------------------------+
          |
          v
  +---------------------------+
  | Dense-to-SDR Encoder      |
  | - stable top-k sparsity   |
  | - shared SDR contract     |
  +---------------------------+
          |
          v
  +---------------------------+         +----------------------------------+
  | Wernicke-Like Region      |<------->| Hippocampus                      |
  | - semantic parse          |         | - pattern separation             |
  | - cue generation          |         | - pattern completion             |
  +---------------------------+         | - replay / sleep consolidation   |
          |                             +----------------------------------+
          v
  +---------------------------+         +----------------------------------+
  | DLPFC / ACC / OFC / BG    |<------->| SGW / Thalamus                   |
  | HTM Control Regions       |         | - sparse global broadcast        |
  | - budget / conflict       |         | - surprise-based gating          |
  | - policy / action select  |         +----------------------------------+
  +---------------------------+                        |
          |                                           v
          |                             +----------------------------------+
          +---------------------------->| White Matter (IP-ESN)            |
                                        | - long-range routing dynamics    |
                                        | - intrinsic plasticity           |
                                        +----------------------------------+
                                                       |
                                                       v
                                        +----------------------------------+
                                        | Local HTM Cortical Clusters      |
                                        | - cells per column               |
                                        | - predictive cells               |
                                        | - winner cells                   |
                                        | - distal segment style memory    |
                                        +----------------------------------+
                                                       |
                                                       v
                                        +----------------------------------+
                                        | Broca-Like Region                |
                                        | - message plan                   |
                                        | - syntax frame                   |
                                        | - lexical selection              |
                                        +----------------------------------+
                                                       |
                                                       v
                                        +----------------------------------+
                                        | Renderer / Output Surface        |
                                        | - grammatical linearization      |
                                        | - final text output              |
                                        +----------------------------------+
```

### Predictive Compute Saving

```text
Normal path:
  input -> SDR -> predict -> gate -> route -> commit -> replay

Fast path:
  if HTM prediction confidence is high:
    - skip deep hippocampal completion
    - skip dormant clusters
    - reuse predicted control path

Full path:
  if surprise / mismatch is high:
    - wake more clusters
    - run hippocampal completion
    - trigger ACC repair path
    - allow broader recall and re-planning
```

### Anatomical Region Map

```text
+-----------------------------------------------------------------------------------+
| Anatomical Software Partition                                                     |
+-----------------------------------------------------------------------------------+

  Sensory / Input Side
    [Text files / queries]
      -> [LLaMA 3.2 embedding backend]
      -> [Dense-to-SDR encoder]

  Language Comprehension Side
    [Wernicke-like region]
      - semantic parse
      - question type detection
      - retrieval cue generation

  Executive / Control Side
    [DLPFC-like region]
      - task focus
      - compute budget
      - fast-path / full-path switch

    [ACC-like region]
      - mismatch monitoring
      - conflict detection
      - repair trigger

    [OFC / vmPFC-like region]
      - answer policy
      - verbosity bias
      - uncertainty style

    [Basal ganglia-like gate]
      - competing response plan selection
      - suppression of non-winning plans

    [Limbic salience layer]
      - recall weighting
      - source priority
      - novelty / salience bias

  Memory / Routing Side
    [Hippocampus]
      - episodic replay buffer
      - pattern separation
      - pattern completion
      - sleep consolidation

    [SGW / thalamus]
      - sparse broadcast board
      - surprise-based gating

    [White matter / IP-ESN]
      - long-range context routing
      - transient dynamical coupling

  Cortical Core
    [Local HTM cortical clusters]
      - cells per column
      - predictive cells
      - winner cells
      - distal segment style sequence memory

  Language Production Side
    [Broca-like region]
      - preverbal message
      - syntax frame
      - lexical selection

    [Renderer]
      - grammatical linearization
      - final text surface
```

### Tick Cycle

```text
+-----------------------------------------------------------------------------------+
| One Global Tick                                                                    |
+-----------------------------------------------------------------------------------+

  1. sense
       read text / dense embedding / replay event

  2. encode
       dense vector -> SDR

  3. local_predict
       HTM clusters predict next support
       control regions estimate confidence / burst / conflict

  4. completion_check
       if prediction is strong:
         skip deep hippocampal completion
       else:
         run hippocampal pattern completion

  5. cluster_activation
       predicted-active clusters wake up
       dormant clusters stay idle
       high-surprise clusters are re-awakened

  6. gate
       SGW ranks signals by surprise / novelty / persistence

  7. broadcast
       sparse global workspace emits shared context

  8. route
       white matter / IP-ESN routes context across long-range paths

  9. comprehend / plan
       Wernicke interprets
       DLPFC / ACC / OFC / limbic / BG coordinate control

 10. produce
       Broca assembles message -> syntax -> surface sentence
       Renderer emits final text

 11. commit
       active HTM clusters update sequence memory

 12. store
       hippocampus stores event trace for replay and sleep
```

### Fast Path vs Full Path

```text
Fast path:
  strong prediction
    -> skip deep completion
    -> skip dormant clusters
    -> narrow recall
    -> reuse predicted control trajectory

Full path:
  high surprise / mismatch
    -> hippocampal completion on
    -> more clusters activated
    -> ACC repair loop on
    -> broader recall and re-planning
    -> higher compute spend
```

### Current Project State

```text
Implemented:
  - HTM-style cortical clusters with TM-like cells / winner cells / segments
  - thalamic SGW
  - hippocampal replay, separation, completion
  - IP-ESN white matter
  - Wernicke/Broca style language path
  - controller regions (DLPFC, ACC, OFC, BG, limbic)
  - prediction-driven dormant cluster skipping
  - text-file ingestion / validation / answering MVP

Not finished yet:
  - true learned output decoder
  - full multimodal adapters
  - htm.core parity at every low-level heuristic
  - large-scale benchmark and production hardening
```

## Why this MVP exists

The original architecture is promising, but it has a large number of moving parts. The first goal is not scale. The first goal is to make timing and state transitions unambiguous.

The MVP therefore fixes one global update contract:

1. encode dense input into SDR
2. run local cortical prediction
3. compute surprise and gate signals into SGW
4. broadcast a compact global context
5. route context through white matter
6. commit local learning
7. persist the event into hippocampal replay memory

## Repository layout

- `docs/IMPLEMENTATION_SPEC.md`: implementation-first architecture spec
- `docs/DATA_PIPELINE.md`: dataset layout and supported text formats
- `data/inbox/`: place textbook, QA, and mixed-format text corpora here
- `data/reports/`: validation reports are written here
- `src/dhe_v2/`: Python MVP package
- `src/dhe_v2/cli/demo.py`: simple end-to-end demo loop
- `src/dhe_v2/cli/train_text.py`: stream text files into the MVP engine
- `src/dhe_v2/cli/validate_data.py`: inspect and validate training corpora
- `src/dhe_v2/cli/colab_run.py`: Colab-friendly ingest + sleep + QA pipeline
- `docs/COLAB_QUICKSTART.md`: Colab setup guide
- `notebooks/dhe_v2_colab.ipynb`: starter notebook for Colab execution

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
python -m dhe_v2
python -m dhe_v2.cli.validate_data --root data\inbox
python -m dhe_v2.cli.train_text --root data\inbox
```

## Colab quick start

If you want to move this repo into Google Colab and start from a runnable notebook, use:

- [docs/COLAB_QUICKSTART.md](C:\Users\danie\OneDrive\Documents\New project\docs\COLAB_QUICKSTART.md)
- [notebooks/dhe_v2_colab.ipynb](C:\Users\danie\OneDrive\Documents\New project\notebooks\dhe_v2_colab.ipynb)

The Colab runner performs:

1. dependency installation
2. `HF_TOKEN` setup
3. `llama32` backend verification
4. dataset validation
5. ingestion into the HTM memory stack
6. one sleep consolidation pass
7. one sample question/answer pass
8. JSON report export to `data/reports/colab_run_summary.json`

You can also run the same flow from a shell:

```bash
PYTHONPATH=src python -m dhe_v2.cli.colab_run --root data/inbox
```

To fail fast unless the real LLaMA 3.2 backend is active:

```bash
PYTHONPATH=src python -m dhe_v2.cli.check_llama32 --require-live-backend
PYTHONPATH=src python -m dhe_v2.cli.colab_run --root data/inbox --require-llama32
```

## Current scope

Implemented now:

- dense-to-SDR encoder with stable top-k sparsification
- HTM-like local transition memory
- SGW gating based on surprise, novelty, and persistence
- lightweight ESN white matter with intrinsic plasticity updates
- hippocampal replay buffer with phase-tagged events
- deterministic tick-based scheduler
- streaming text dataset loader for textbook, QA, jsonl, json, csv, and markdown corpora
- dataset validator with machine-readable reports
- sparse ESN routing that avoids dense workspace mask materialization

Planned next:

- multimodal encoders
- Triton/CUDA sparse kernels
- structural plasticity during sleep replay
- learned decoders and benchmark tasks

## Text encoder backend

The text path is structured as:

1. text -> dense embedding backend
2. dense embedding -> SDR encoder

The default requested backend is now `LLaMA 3.2`, using pooled hidden states as the dense embedding.
If the optional `torch` / `transformers` stack or model weights are not available, the code falls back to the hashed text adapter unless fallback is disabled in config.

For the real Meta backend, one of these must be available:

- a valid `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` with access to the gated repo
- a local model directory set through `config.text_adapter.local_model_path`

To prepare the optional backend:

```powershell
pip install -e .[llama32]
```
