# DHE-v2 System TODO

## Status Summary

This document reflects the current progress of this repository.

- `Completed`: implemented and basically verified
- `In Progress`: partly implemented, but not yet complete at the system level
- `Open`: not started in earnest, or a core part is still missing

## P0: Immediate Bottlenecks

- `[Completed]` `src/dhe_v2/encoder.py`
  - added the sparse input path
  - added a NumPy backend
  - kept the Python fallback
  - remaining:
    - Triton/CUDA projection kernel
    - approximate top-k

- `[Completed]` `src/dhe_v2/white_matter.py`
  - replaced the dense recurrent path with a sparse fan-in structure
  - added a NumPy backend
  - kept the Python fallback
  - remaining:
    - PyTorch/Triton backend
    - more aggressive blocked/sparse matvec

- `[Completed]` `src/dhe_v2/hippocampus.py`
  - added a clone/anchor/workspace based index
  - added a bit-level inverted posting index
  - reduced dependence on full-buffer replay scans
  - remaining:
    - ANN/vector database integration
    - learned retrieval score

## P1: Scaling Risks

- `[Open]` `src/dhe_v2/scheduler.py`
  - cluster batch processing
  - per-cluster state sharding
  - event-driven skip path

- `[In Progress]` `src/dhe_v2/htm.py`
  - done:
    - transition pruning
    - per-bit top transition retention
    - sleep structural consolidation
    - TM-style `cells per column`
    - `winner cell`
    - `distal segment` style local synapse groups
    - prediction from `active/matching segment`
  - remaining:
    - tighten `htm.core` parameter and behaviour parity
    - stronger per-source fan-out hard cap
    - cluster-level memory budget
    - finer global pruning policy during sleep

- `[Open]` `src/dhe_v2/sgw.py`
  - done:
    - adaptive gate floor
  - remaining:
    - hashed novelty summary
    - history reservoir sampling
    - separation of recent and long-term novelty

## P1: Architectural Vulnerabilities

- `[In Progress]` Time contract drift
  - done:
    - strict tick-based update contract
    - separate entry point for the sleep cycle
  - remaining:
    - fully separate active and sleep schedulers
    - explicit phase assertions
    - replay event schema versioning

- `[In Progress]` Pattern completion over-dominance
  - done:
    - block low-confidence clone recall
  - remaining:
    - cue preservation floor
    - completion confidence threshold
    - mismatch-based input override

- `[In Progress]` Clone explosion
  - done:
    - clone pruning during sleep
  - remaining:
    - clone reuse pressure
    - entropy-driven anchor resizing
    - clone budget telemetry

- `[In Progress]` Long-term pattern contamination
  - done:
    - prune low-support patterns
  - remaining:
    - surprise-reduction conditions beyond support count
    - held-out replay validation
    - quarantine/promote stages

## P1: Cortical Language Architecture

- `[Open]` Wernicke-like cortical region
  - goal:
    - add a cortical column region that decomposes input text into semantic and contextual units
    - split HTM clusters by role, like a "language comprehension map"
  - implementation items:
    - semantic feature columns
    - phrase/role/context disambiguation columns
    - question type detection
    - memory recall cue generation for hippocampus/SGW
  - output contract:
    - `intent_sdr`
    - `semantic_context_sdr`
    - `query_constraints`
    - `concept_graph`
    - `message_seed`
  - HTM-first optimization:
    - predicted semantic parse reuse
    - low-surprise clause skip
    - selective disambiguation only on conflict

- `[Open]` Broca-like cortical region
  - goal:
    - add a cortical column region that takes recalled patterns and semantic constraints and handles answer planning, grammaticalization, and surface sentence generation the way a person actually assembles a sentence
  - implementation items:
    - response planning columns
    - preverbal message assembly
    - syntax frame selection
    - lexical selection
    - utterance assembly loop
    - answer confidence and stop condition
  - output contract:
    - `message_plan`
    - `syntax_frame`
    - `lexical_plan`
    - `response_plan_sdr`
    - `utterance_sdr`
    - `verbal_output_tokens`
  - HTM-first optimization:
    - predicted syntax frame reuse
    - fill lexical slots only when prediction confidence is low
    - surface realization fast path for common constructions

- `[Open]` Wernicke <-> Broca loop
  - goal:
    - connect comprehension and production so they refine each other through a repeated loop rather than one direction
  - implementation items:
    - semantic parse -> retrieval -> response plan -> self-check loop
    - mismatch correction path
    - global context sharing through SGW broadcast

- `[Open]` Human-like sentence production pipeline
  - goal:
    - design the project's text decoding so it follows the same stages as "gather thoughts -> organise concepts -> choose grammatical structure -> build the surface sentence -> emit text"
  - implementation items:
    - intent formation stage
    - concept assembly stage
    - preverbal message stage
    - syntactic framing stage
    - lexical selection stage
    - surface realization stage
    - orthographic rendering stage
  - reference documents:
    - `docs/LANGUAGE_PRODUCTION_PLAN.md`
    - `docs/ANATOMICAL_HTM_ARCHITECTURE.md`

## P1: Anatomical Control Architecture

- `[In Progress]` Dorsolateral PFC-like controller
  - goal:
    - hold the current task and response goal, and distribute the compute budget
  - implementation items:
    - done:
      - `dlpfc_controller.py`
      - clustering inside the HTM region
      - choose the `fast` / `full` path from prediction confidence
      - decide the memory item budget
    - remaining:
      - connect cluster skipping at the scheduler level
      - strengthen subgoal maintenance with multiple HTM traces
      - long-horizon plan cache

- `[In Progress]` Orbitofrontal / Ventromedial policy controller
  - goal:
    - tune the value, appropriateness, verbosity, and safety policy of an answer
  - implementation items:
    - done:
      - `ofc_policy.py`
      - clustering inside the HTM region
      - verbosity control from groundedness and conflict
      - hedged answer policy
    - remaining:
      - finer response value scoring
      - separate the safety policy
      - task-conditioned answer depth

- `[In Progress]` ACC-like conflict monitor
  - goal:
    - detect semantic conflict, syntactic conflict, and recall mismatch, then trigger replanning
  - implementation items:
    - done:
      - `acc_monitor.py`
      - clustering inside the HTM region
      - semantic/recall/syntax conflict score
      - repair trigger
    - remaining:
      - refine mismatch escalation
      - store contradiction traces
      - sleep-time repair feedback

- `[In Progress]` Basal ganglia-like gate
  - goal:
    - choose one of several competing response plans and suppress computation on the rest
  - implementation items:
    - done:
      - `basal_ganglia_gate.py`
      - clustering inside the HTM region
      - response plan competition
      - winner-take-most selection
    - remaining:
      - connect route suppression to the scheduler
      - multi-plan search budget
      - utterance-level re-gating

## P1: Hardcoded Old-Cortex / Limbic Modules

- `[Open]` Hardcoded allocortex/paleocortex controller layer
  - goal:
    - implement some allocortical and limbic functions as hardcoded modules instead of fully learned ones, and feed them into answer policy
  - candidate modules:
    - salience evaluator
    - curiosity / novelty bias
    - threat / safety filter
    - relevance gate
    - goal persistence controller
  - anatomical mapping:
    - an allocortex/paleocortex inspired heuristic layer
    - adjusts only high-level policy above the main HTM loop and never generates sentences itself

- `[Open]` Hippocampus-facing hardcoded memory controller
  - goal:
    - control which memories to recall first and which replay to reinforce through rule-based policy
  - implementation items:
    - recall priority rules
    - emotionally/salience weighted recall
    - conflict suppression between competing memories

- `[Open]` Answer policy controller
  - goal:
    - let the paleocortex/limbic modules tune the response tendency before Broca output
  - implementation items:
    - concise vs detailed mode bias
    - safe refusal path
    - uncertainty expression policy
    - repetition suppression

- `[In Progress]` Limbic salience layer
  - goal:
    - apply a salience bias to memory recall and utterance planning
  - implementation items:
    - done:
      - `limbic_salience.py`
      - clustering inside the HTM region
      - recall weighting from focus/cue overlap
      - source tick bias
    - remaining:
      - novelty prioritization
      - low-salience suppression
      - sleep-derived salience consolidation

## P1: HTM-First Compute Saving

- `[In Progress]` Predictive compute budget
  - goal:
    - skip or shrink computation on paths where HTM prediction confidence is high
  - implementation items:
    - done:
      - per-question prediction confidence
      - controller layer HTM telemetry
      - skip path criteria
      - reduced deep recall
      - hippocampus completion fast path
    - remaining:
      - per-module prediction confidence
      - SGW broadcast suppression
      - finer scheduler cluster skipping

- `[In Progress]` Fast path / full path scheduler
  - goal:
    - make semantic parse, recall, syntax framing, and rendering all follow the same compute policy
  - implementation items:
    - done:
      - fast semantic path
      - full recall path
      - repair-only recomputation entry
      - shared engine completion fast path
    - remaining:
      - connect fast syntax frame reuse directly to HTM prediction
      - render verification skip rule
      - cluster-level full-path escalation

- `[In Progress]` Prediction-driven cluster activation
  - goal:
    - stop running every HTM cluster all the time and activate only what is needed
  - implementation items:
    - done:
      - predicted-active cluster mask
      - dormant cluster skipping
      - surprise-triggered wake-up
      - periodic dormant recheck
    - remaining:
      - finer cluster routing granularity
      - SGW-selected cluster feedback
      - recalibrate activation priors after sleep

## P2: Data Pipeline Risks

- `[In Progress]` `src/dhe_v2/data.py`
  - done:
    - validation-first workflow
    - streaming record iteration path
  - remaining:
    - large JSON size warning
    - specify a chunked parsing strategy
    - memory budget based validation

- `[Open]` `src/dhe_v2/text_adapter.py`
  - done:
    - hashed text vectorizer
  - remaining:
    - pretrained embedding adapter
    - separate section/title channels
    - record collision metrics
    - dedicated Wernicke/Broca input channels
    - syntax cue / discourse cue adapter

## P2: Quality and Experimentation Gaps

- `[Open]` Reconstruction benchmark
  - masked corruption benchmark
  - top-down completion precision/recall
  - before/after sleep comparison

- `[Open]` Language-function benchmark
  - Wernicke-like understanding accuracy
  - Broca-like response assembly accuracy
  - retrieval-to-answer consistency
  - question answering success rate on textbook + QA corpus

- `[Completed]` Sleep consolidation
  - replay-driven HTM reinforcement
  - white matter replay
  - structural plasticity during sleep

- `[Open]` Observability
  - what exists now:
    - mean surprise
    - replay size
    - reservoir norm
    - some sleep metrics
  - remaining:
    - clone utilization
    - CA1 recall hit rate
    - SGW saturation rate
    - run report JSON
    - Wernicke parse confidence
    - Broca plan confidence
    - old-cortex salience traces

## P2: Answering Stack

- `[Open]` Non-LLM answer execution path
  - goal:
    - complete the full path "question input -> comprehension -> memory recall -> thought organisation -> grammar construction -> sentence production" inside the project's own modules
  - implementation items:
    - question ingestion API
    - Wernicke semantic parse stage
    - hippocampal recall stage
    - message planning stage
    - syntax framing stage
    - Broca response planner
    - token/string renderer

- `[Open]` Response renderer
  - goal:
    - turn SDR and plan state into actual text answers while reflecting a human-like utterance assembly process
  - implementation items:
    - controlled template renderer
    - slot filling from recalled facts
    - grammatical linearization
    - sentence stitching
    - final verification pass

## P3: Codebase Hygiene

- `[Open]` `__pycache__` cleanup
  - `.gitignore` exists, but build artefacts have not been cleaned up yet

- `[Open]` Prevent documentation/implementation drift
  - document the config snapshot
  - release checklist
  - TRD/spec/code alignment pass

## Recommended Next Actions

1. Define the input and output contracts of the DLPFC/ACC/basal ganglia/limbic modules against `docs/ANATOMICAL_HTM_ARCHITECTURE.md`.
2. Add the HTM prediction-confidence driven fast path / full path scheduler.
3. Refine the controller HTM region down to `cells/segments` level, closer to `htm.core`.
4. Add the reconstruction benchmark and the language-function benchmark.
