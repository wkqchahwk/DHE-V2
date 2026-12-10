# Human-Like Language Production Plan

## Goal

Text decoding in this project should not work like the direct token prediction of a typical LLM. It should follow the same staged structure a person goes through: gathering thoughts, arranging them grammatically, and then speaking.

The core principles:

- An answer is not produced immediately.
- Meaning and intent are organised first.
- A grammatical structure is chosen next.
- Surface sentences and character streams are assembled last.

## Target Production Pipeline

### 1. Intent Formation

On receiving a question the system does not emit words right away; it first builds an intent state.

- classify the question type
- decide the purpose of the answer
- select the scope of memory needed
- decide answer length, confidence, and safety policy

Output:

- `intent_sdr`
- `response_mode`
- `retrieval_scope`

### 2. Concept Assembly

The Wernicke-like region and the hippocampus cooperate to collect the concept units the answer needs.

- core concepts
- supporting concepts
- temporal, causal, and comparative relations
- information that may be omitted versus information that must be included

Output:

- `concept_graph`
- `fact_slots`
- `priority_concepts`

### 3. Preverbal Message

This corresponds to the stage where a person silently works out what they are going to say before speaking.

- the central claim of the answer
- the order of the evidence
- whether to include examples
- a rough sentence count

Output:

- `message_plan`
- `claim_sequence`
- `support_sequence`

### 4. Syntactic Framing

The Broca-like region turns the preverbal message into a grammatical structure.

- choose declarative, interrogative, explanatory, or comparative structure
- place subject, predicate, object, and modifier slots
- decide clause and sentence boundaries
- choose connective structure and ending form

Output:

- `syntax_frame`
- `sentence_templates`
- `slot_binding_plan`

### 5. Lexical Selection

Fill the grammatical slots with actual words and expressions.

- choose vocabulary that matches the concept
- suppress repetition
- tune difficulty and tone
- balance domain terms against plain language

Output:

- `lexical_plan`
- `selected_terms`
- `style_constraints`

### 6. Surface Realization

Assemble the surface sentence.

- decide particles, endings, and connectives
- control sentence length
- check local grammatical agreement
- linearize into a readable order

Output:

- `utterance_plan`
- `surface_sentence_units`

### 7. Orthographic Rendering

Convert to the final character-level output.

- spacing
- punctuation
- line breaks
- final consistency check

Output:

- `verbal_output_text`

## Mapping to This Project

### Wernicke-like Region

Responsibilities:

- understanding the question
- extracting semantic structure
- generating retrieval cues
- building the concept graph

### Hippocampus + SGW

Responsibilities:

- recalling relevant memories
- arbitrating competing memories
- providing global context

### Broca-like Region

Responsibilities:

- building the message plan
- selecting the syntax frame
- lexical selection
- surface realization

### Old-Cortex / Limbic Controllers

Responsibilities:

- salience weighting
- uncertainty policy
- relevance gate
- safe response policy
- verbosity bias

## Why This Matters

Following this structure gives the project the following properties instead of being a plain next-token generator.

- Thought and sentence construction are separated.
- Memory recall and sentence generation have separate responsibilities.
- Grammatical errors and semantic errors can be handled at different stages.
- It moves closer to a human-like model of language production.

## Required New Modules

- `wernicke.py`
- `broca.py`
- `language_controller.py`
- `renderer.py`
- `answering_stack.py`

## Recommended Build Order

1. Define the `intent_sdr`, `concept_graph`, `message_plan`, and `syntax_frame` types
2. Implement the Wernicke-like semantic parser
3. Implement the Broca-like sentence planner
4. Implement the controlled renderer
5. Wire the end-to-end path from question through memory and sentence assembly to string output
