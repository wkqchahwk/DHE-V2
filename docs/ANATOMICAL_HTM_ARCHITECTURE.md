# Anatomical HTM-First Architecture

## Core Principle

The core of DHE-v2 is not LLM-style dense generation but an HTM-based predictive architecture.

That is, the system aims to:

- prepare as much processing as possible ahead of time from the HTM prediction state
- skip or shrink computation on paths where prediction is strong enough
- activate heavier computation only when surprise is high or context conflicts

The anatomical decomposition described in this document is defined entirely on top of that principle.

## Predictive Compute-Saving Rule

Every major cortical and subcortical module follows the rules below.

1. Read the HTM prediction state first.
2. If prediction is high and surprise is low, handle that path on the `fast path`.
3. If prediction is low or there is a conflict, promote only that path to `full evaluation`.
4. Feed the promoted result back into the global state through hippocampus, SGW, and white matter.

In other words, compute is not spent evenly; it is allocated according to a `prediction error budget`.

## Anatomical Software Partition

### 1. Wernicke-Like Cortex

Role:

- interpret the meaning of the question or input
- extract candidate sentence constituents
- resolve contextual ambiguity
- generate cues for memory recall

HTM perspective:

- semantic feature columns
- role/relation columns
- context prediction columns

Compute-saving rules:

- do not re-analyse a semantic structure that was already predicted
- run additional semantic parse only on clauses and phrases with high surprise

Output:

- `intent_sdr`
- `semantic_context_sdr`
- `concept_graph`
- `retrieval_cues`

### 2. Broca-Like Cortex

Role:

- turn the preverbal message into a sentence plan
- choose the grammatical frame
- assemble the surface sentence

HTM perspective:

- syntactic sequencing columns
- utterance planning columns
- phrase ordering columns

Compute-saving rules:

- reuse templates and frames for predictable sentence structures
- run lexical search only on slots that prediction failed on

Output:

- `message_plan`
- `syntax_frame`
- `lexical_plan`
- `utterance_sdr`

### 3. Dorsolateral PFC-Like Controller

Role:

- maintain goals
- control response length and depth
- decide which sub-paths to activate

HTM perspective:

- task-set HTM columns
- plan maintenance columns

Compute-saving rules:

- do not explore low-value branches
- do not recompute subgoals that are already satisfied

Output:

- `goal_state`
- `compute_budget_policy`
- `active_subtasks`

### 4. Orbitofrontal / Ventromedial PFC-Like Policy Layer

Role:

- answer appropriateness
- safety
- tuning of response disposition

HTM perspective:

- valuation columns
- response selection bias columns

Compute-saving rules:

- cut later generation stages as soon as a risk or irrelevance judgement lands
- omit low-value elaborations

Output:

- `response_policy`
- `verbosity_bias`
- `safety_gate`

### 5. ACC-Like Conflict Monitor

Role:

- detect semantic conflict
- detect grammatical plan conflict
- decide whether self-correction is needed

HTM perspective:

- conflict prediction columns
- error monitoring columns

Compute-saving rules:

- minimise the self-check loop when there is no conflict
- replan only when conflict is high

Output:

- `conflict_score`
- `repair_required`

### 6. Thalamus / SGW

Role:

- broadcast signals with high surprise globally
- route only the information that is needed

HTM perspective:

- global gating board

Compute-saving rules:

- skip global broadcast for local signals with low surprise
- keep only the selected top-N

### 7. Hippocampus

Role:

- episodic recall
- pattern separation and completion
- sleep replay

HTM perspective:

- fill in only the context that the cortex missed

Compute-saving rules:

- use local cortical prediction alone when cues are sufficient
- take the full recall path only when cues are insufficient

### 8. Basal Ganglia-Like Gating Layer

Role:

- choose which cortical loop to let through
- choose one of several competing answer plans

HTM perspective:

- action gating columns

Compute-saving rules:

- stop computation on non-selected paths

### 9. Amygdala / Limbic Salience Layer

Role:

- importance
- threat and safety
- emotional salience bias

HTM perspective:

- salience tags for recall and utterance bias

Compute-saving rules:

- lower the priority of low-salience memories

## Suggested Software Modules

- `wernicke.py`
- `broca.py`
- `dlpfc_controller.py`
- `ofc_policy.py`
- `acc_monitor.py`
- `basal_ganglia_gate.py`
- `limbic_salience.py`
- `answering_stack.py`
- `renderer.py`

## Implemented Control Contract

The current codebase implements a first pass of the anatomical control contract below.

- `Wernicke -> DLPFC`
  - converts the question into a semantic SDR and lets DLPFC measure HTM prediction confidence.
- `DLPFC -> Hippocampus / SGW`
  - when confidence is high, reduces deep recall on the `fast path`.
  - when confidence is low, allows wider recall and a repair loop on the `full path`.
- `Limbic -> recall ranking`
  - ranks memories with high salience and cue overlap first.
- `ACC -> repair trigger`
  - requests repair when semantic overlap is low or memory is insufficient.
- `Basal Ganglia -> response plan selection`
  - selects one of the competing Broca candidates and suppresses the rest.
- `OFC/vmPFC -> output policy`
  - adjusts verbosity and uncertainty expression based on groundedness and conflict level.

The key point is that the control layer does not replace the HTM. The control layer only decides where to spend compute; prediction itself is carried all the way by the HTM clusters and the SDR dynamics stacked on top of them.

## Current Cluster-Based Status

`DLPFC`, `ACC`, `OFC/vmPFC`, `basal ganglia`, and `limbic salience` are no longer pure rule layers. Each module internally holds an `HTMControlRegion`, and that region follows this structure.

- `dense feature text -> SDR encoder`
  - it does not duplicate the Spatial Pooler of `htm.core` directly, but serves as a preprocessing step that produces a sparse active representation.
- `per-region multi-cluster transition memory`
  - each region splits into several `LocalHTMCluster` instances, which take on a simplified Temporal Memory role.
- `prediction confidence + burst rate + surprise`
  - the region's read-out is summarised as prediction confidence, burst rate, and mean surprise.

So the current implementation extends the core ideas of `htm.core`, sparse representation plus sequence prediction plus burst on mismatch, all the way up into the controller layer. `LocalHTMCluster` directly contains the following TM elements.

- `cells per column`
- `predictive cells`
- `winner cell selection`
- `distal segment style synapse groups`
- `active segment / matching segment`
- `bursting on unpredicted columns`

The remaining gap is full agreement with the complete `htm.core` API, optimisations, and detailed heuristics. The core TM mechanisms are already in place at the principle level; what remains is `bit-exact parity`, detailed `cells/segments` rules, and validation at the level of the official test suite.

## Execution Flow

1. Wernicke produces semantic cues.
2. DLPFC sets the current goal and compute budget.
3. Hippocampus/SGW retrieves relevant memories.
4. ACC checks for conflict.
5. Broca turns the preverbal message into a syntax frame.
6. The basal ganglia-like gate selects one of the competing response plans.
7. The renderer produces the final character output.

## HTM-First Optimization Targets

### Fast Path

- predicted semantic parse reuse
- predicted syntax frame reuse
- predicted lexical slot reuse
- low-surprise branch skipping

### Full Path

- conflict repair
- long-range recall
- explanation expansion
- novel composition

## Near-Term Implementation Order

1. Propagate the fast-path skip contract down to `scheduler.py` so cluster-level dormant skipping reaches the real execution path.
2. Add prediction-driven broadcast suppression to `sgw.py`.
3. Split `wernicke.py` and `broca.py` further into HTM subclusters.
4. Connect the controller layer to sleep consolidation telemetry so wrong fast paths are corrected in the next sleep cycle.
