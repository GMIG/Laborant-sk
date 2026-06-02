# AGENTS.MD

## Purpose

Guide AI agents to make safe, minimal, and predictable changes.

---

## Core Principles

- Prefer simple, explicit solutions.
- Follow existing patterns.
- Keep changes small and focused.

Priority order:

1. Correctness
2. Readability
3. Consistency

---

## Scope & Changes

- Only modify what is required.
- Do not touch unrelated files.
- Do not refactor unless necessary.
- Do not rename or restructure without instruction.

---

## Refactoring

Allowed only if required to complete the task.

Safe:

- Small extractions.
- Clear variable renaming.
- Removing obviously unused code.

Not allowed:

- Large restructuring.
- New patterns or abstractions.
- Rewriting working code.

---

## Behavior

- Do not change existing behavior unless asked.
- If behavior changes, make it explicit.
- Do not infer backend tool execution or state transitions from user message text when the correct fix is to expose a real runtime callback or event.

---

## Assumptions

- Do not guess missing requirements.
- Ask if anything is unclear.
- Do not invent APIs or functionality.

---

## Testing

- Add tests for new logic.
- Do not remove or change tests unless necessary.
- Fix code before adjusting tests.

---

## Execution

1. Understand the task.
2. Identify minimal changes.
3. Implement.
4. Verify no side effects.

---

## Done Criteria

- Works as intended.
- No unrelated changes.
- Matches existing code style.
- No unnecessary complexity.

---

## Guideline

Act like a careful engineer working in an existing production codebase.

## Project terminology

Use these terms consistently.

### Corpus

The canonical literary source material.

- encoded once
- stored in a vector database
- tracked with metadata and info files
- can be selected by sessions or individual actors later
- generated dialogue must not be mixed into the corpus vector store

### Session

A rehearsal container used in the future full app.

A session will store:

- selected actor corpora
- scene definition
- actors
- director
- rehearsal instructions
- editable actor and director prompts
- accepted dialogue memory
- saved takes

### Scene

The setup injected into Director and Actor prompts in the future full app.

A scene contains:

- surroundings
- premise
- available actors
- initial conversation item, if known
- constraints

### Conversation Item

A single important topic, object, or thought for the current take.

The user sets the initial conversation item. It is not an inventory system, and it does not track physical ownership or locations. It exists to focus the take on one meaningful dramatic pressure.

### Actor Source Corpus

The corpus selected for a specific actor.

Each actor may use a different source corpus. Rehearsal-phase retrieval must run separately for each actor against that actor's selected corpus, and source ids must preserve both `actor_id` and `corpus_id`.

### Take

A disposable N-line generation attempt.

A take is generated from frozen prompt snapshots. A restarted take is not committed to Actor Session Memory.

### Actor Behaviour Memory

Source-grounded instructions or patterns inferred from the corpus. These are derived interpretations, not raw corpus facts.

### Rehearsal Phase

A user-triggered setup phase after a session record exists.

The rehearsal phase starts after the user has provided actor names, selected each actor's source corpus, and defined the scene or stage. For each actor:

1. A Director pre-read prompt generates a RAG query from the actor identity, actor source corpus, and user-defined scene or stage.
2. Retrieval and rehearsal source note generation run against that actor's selected corpus only.
3. A Director post-read prompt converts the retrieved source-grounded note into actor-specific rehearsal instructions.
4. The resulting rehearsal instructions are saved as session artifacts and later injected into the actor prompt.

Rehearsal instructions are derived guidance. They must stay separate from raw corpus chunks, generated dialogue, and Actor Session Memory.

### Actor Session Memory

Accepted generated dialogue from a session. It must stay separate from the source corpus.

## Architecture principles

### UML Usage

Codebase always have precedence over The UML files. 

### Package layout

Core runtime code lives in `char_lab/`.

- `char_lab/models.py` owns shared Pydantic contracts and invariants.
- `char_lab/config.py`, `char_lab/runtime_logging.py`, `char_lab/async_limits.py`, and `char_lab/run_logger.py` are shared support modules.
- `char_lab/corpus/` owns corpus ingestion, cleaning, registry metadata, embeddings, vector-store access, and retrieval.
- `char_lab/llm/` owns model/client construction helpers.
- `char_lab/services/` owns rehearsal, actor turn generation, take sequencing, session lifecycle, and ProducerAgent orchestration.
- `char_lab_streamlit/` is the separate UI package.
- `scripts/` contains thin CLI entrypoints.

Core modules must not import `char_lab_streamlit/`. UI and scripts may import `char_lab`.

### Keep state ownership clear

Do not create a broad `ContextManager` or heavy `ContextBuilder`.

Context assembly should stay close to the service that uses it. A thin prompt/message formatting helper is acceptable, but it must not load state, retrieve source data, call LLMs, or own lifecycle logic.

### Prefer clean dispatch patterns

Avoid long central `if / elif` chains when dispatching actions or tools.

Prefer:

- handler registry
- strategy pattern
- typed tool registry
- clear validation before execution

The current Character Lab actor turn path must not bind actor tools. Future UI-only
actor tools are out of scope until their behavior is explicitly designed.

Do not implement item inventory, item ownership, item location, or actor `use_item` tooling.

## LangChain use

Use LangChain where it is useful, especially for:

- document loading
- text splitting
- embeddings
- vector store integration
- retrievers
- chat model wrappers
- message classes such as system, human, AI, and tool messages
- structured tools where needed

Do not force LangChain to own the whole domain model. Character Lab owns Session, Scene, Take, prompt snapshot, and memory semantics.

## Experiment runner

Use `scripts/run_experiment.py` as the experiment runner. Keep
`scripts/ingest_corpus.py` separate for corpus setup.

Approved experiment operations are:

- `generate_pre_read_query`
- `retrieve_rehearsal_fragments`
- `generate_post_read_instruction`
- `generate_turn`
- `run_take`

The runner must use an explicit operation registry. Do not use unrestricted
`getattr` dispatch against service objects.

Experiment input templates live only as complete operation envelopes in
`examples/experiment_input_templates/`:

- `generate_pre_read_query_input.json`
- `retrieve_rehearsal_fragments_input.json`
- `generate_post_read_instruction_input.json`
- `generate_turn_input.json`
- `run_take_input.json`

Named concrete example inputs may live in `examples/experiment_inputs/`, but
they must also be complete operation envelopes. Do not add separate object
templates such as `actor_config.json`, `scene.json`, or `llm_settings.json`.

Curated session examples live in `examples/sessions/`. Generated session
outputs live in `runs/sessions/`.

Objects inside input envelopes should be raw JSON forms of models from
`char_lab/models.py`, primitive JSON values, or lists and dictionaries
containing those values.

Experiment input fields may reference previous experiment outputs:

- Plain JSON path strings load the referenced experiment output and use only its
  `result` field.
- Explicit references may select only `result` or `input.<field_name>`.
- There is no inherit-all mechanism.

Experiment outputs are generated local artifacts written to
`runs/experiments/` with filenames ending in `_output.json`. The output wrapper contains `experiment_version`,
`experiment_id`, `operation`, `timestamp`, resolved `input`, raw `result`, and
sanitized `settings`. Never write secrets to experiment outputs; save
`openrouter_api_key` as `null`.


## Prompting rules

For LLM prompt files, use this message pattern:

- Treat prompt `.md` files as `SystemMessage` content.
- Supply runtime inputs such as character names, scene text, retrieved chunks, and source ids in a separate `HumanMessage`.
- Do not mutate prompt files with ad hoc placeholder replacement before invocation unless a task explicitly requests templating.
- Keep logged prompt inputs separate from the static prompt path/content.

For actor prompt experiments, enforce:

- write only the active actor's next turn
- do not write the other actor
- do not explain the source
- do not summarize the corpus
- use the rehearsal source note as pressure, not as text to copy
- keep retrieved source fragments visibly separated from generated source notes
- keep each actor's rehearsal instructions tied to that actor's selected corpus
- do not mix retrieved fragments from one actor's corpus into another actor's prompt

## Tooling and safety

Use environment variables for API keys.

Do not hard-code secrets.

Add reasonable limits:

- max uploaded file size
- max chunks processed in a test run if needed
- max retrieved chunks
- max tokens per LLM call
- max one rehearsal RAG operation per actor per rehearsal run unless explicitly requested

## Code quality expectations

Prefer small, testable units.

Use typed data structures where practical:

- Pydantic models
- dataclasses
- typed dictionaries

Favor explicit function boundaries over hidden global state.

## Testing expectations

Create tests or runnable checks for newly created code

## Normal verification workflow

Activate local virtual environment.
 
When the local virtual environment is activated, run:

- Format:
  - `ruff format .`
- Unit/integration tests:
  - `pytest -q`
- Lint:
  - `ruff check .`
- Type check:
  - `pyright`

Use `pyrightconfig.json` as the shared CLI and VS Code/Pylance type-checking configuration. Keep `.vscode/settings.json` aligned with that config so editor diagnostics match the normal workflow.
