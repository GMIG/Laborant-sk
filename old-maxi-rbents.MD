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

## Project

StoryLab is a source-grounded rehearsal workbench for literary scene generation.

The long-term application goal is to let a user select public-domain literary corpora, create a session with two actors and a director, run disposable takes, evaluate them, and commit only accepted dialogue to session memory.

The current implementation priority is narrower:

```text
Build the RAG Lab first.
```

The RAG Lab should prove corpus ingestion, retrieval, RAG response generation, RAG evaluation, rehearsal-phase instruction generation, and actor-prompt injection before the full Session / Take / Director system is built.

## Repository bootstrap

If starting from an empty repository, keep setup simple and conventional.

- Use a local Python virtual environment named `.venv`.
- Keep dependency management in `requirements.txt` for the first milestone.
- Create `.env.example` with placeholders, but never overwrite or commit `.env`.
- Initialize Git if needed and create a `.gitignore` before generating corpora or run logs.
- Do not commit `.venv`, `.env`, generated vector stores, cache folders, or large experiment logs.
- Track lightweight placeholders such as `corpora/.gitkeep` and `runs/rag_lab/.gitkeep`.
- Do not introduce Poetry, Pipenv, Hatch, Docker, CI, or deployment setup unless explicitly requested.

Suggested first dependencies for RAG Lab:

```text
python-dotenv
pydantic>=2
langchain
langchain-community
langchain-openai
langchain-chroma
chromadb
ragas
datasets
pandas
tqdm
pytest
ruff
pyright
```

## Current RAG Lab Scope

Focus on reusable RAG infrastructure:

- corpus ingestion
- corpus registry
- persistent vector store per corpus or clearly separated namespace
- retrieval from corpus
- rehearsal source note generation
- actor-specific rehearsal query generation
- actor-specific rehearsal instruction generation
- RAG evaluation
- actor prompt injection
- actor output evaluation
- run logging for experiments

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

A persistent rehearsal container used in the future full app.

A session will store:

- selected actor corpora
- scene definition
- actors
- director
- rehearsal instructions
- editable actor and director prompts
- accepted dialogue memory
- saved takes

The RAG Lab may use a minimal draft session record for rehearsal experiments, but it does not need full session logic yet.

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


### Build Incrementally and Modularly

The UML files describe target boundaries and future integration points. Do not scaffold the full application in one pass.

Build small reusable vertical slices first. For the current milestone, prioritize modules that can later become:

- `CorpusService`
- `CorpusRegistry`
- direct retrieval through `CorpusService`
- rehearsal query and instruction generation
- actor prompt injection logic
- evaluation utilities

Add Session / Take / Director modules only when the current task requires them or when explicitly requested. When adding them, keep them narrow, testable, and aligned with the UML boundaries instead of creating broad boilerplate.

### Keep state ownership clear

Do not create a broad `ContextManager` or heavy `ContextBuilder`.

Context assembly should stay close to the service that uses it. A thin prompt/message formatting helper is acceptable, but it must not load state, retrieve source data, call LLMs, or own lifecycle logic.

### LLMs propose, the application executes

For the future full app:

- director may recommend accept/restart/stop
- the application orchestrator validates and applies state transitions

### Prefer clean dispatch patterns

Avoid long central `if / elif` chains when dispatching actions or tools.

Prefer:

- handler registry
- strategy pattern
- typed tool registry
- clear validation before execution

The current RAG Lab actor turn path must not bind actor tools. Future UI-only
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

Do not force LangChain to own the whole domain model. StoryLab owns Session, Scene, Take, prompt snapshot, and memory semantics.

## Corpus storage rules

Each corpus should have a durable identity and metadata.

Recommended corpus artifacts:

```text
corpora/
  <corpus_id>/
    corpus_info.json
    source.txt
    chunks.jsonl
    vector_store/
```

`corpus_info.json` should include at least:

- corpus id
- title
- author, if known
- language
- source path
- vector store path
- embedding model
- chunking configuration
- chunk count
- creation timestamp
- status

## RAG Lab requirements

The RAG Lab should support the following pipeline:

```text
1. Ingest corpus
2. Create or load a draft session record
3. Capture actor names, actor source corpus selections, and scene or stage
4. For each actor, generate a Director pre-read RAG query
5. Retrieve chunks from that actor's selected corpus
6. Generate a rehearsal source note for that actor
7. Evaluate the rehearsal source note
8. Generate Director post-read rehearsal instructions for that actor
9. Inject rehearsal instructions into the actor prompt
10. Generate actor response
11. Evaluate actor response
12. Save experiment logs
```

## Experiment runner

Use `scripts/run_experiment.py` as the only RAG Lab experiment runner. Keep
`scripts/ingest_corpus.py` separate for corpus setup.

Approved experiment operations are:

- `generate_pre_read_query`
- `retrieve_rehearsal_fragments`
- `generate_post_read_instruction`
- `generate_turn`
- `run_take`

The runner must use an explicit operation registry. Do not use unrestricted
`getattr` dispatch against service objects.

Experiment inputs live only as complete operation envelopes in
`experiment_input_templates/`:

- `generate_pre_read_query_input.json`
- `retrieve_rehearsal_fragments_input.json`
- `generate_post_read_instruction_input.json`
- `generate_turn_input.json`
- `run_take_input.json`

Do not add separate object templates such as `actor_config.json`, `scene.json`,
or `llm_settings.json`. Objects inside input envelopes should be raw JSON forms
of models from `storylab/rag_lab/models.py`, primitive JSON values, or lists and
dictionaries containing those values.

Experiment input fields may reference previous experiment outputs:

- Plain JSON path strings load the referenced experiment output and use only its
  `result` field.
- Explicit references may select only `result` or `input.<field_name>`.
- There is no inherit-all mechanism.

Experiment outputs are written to `runs/experiments/` with filenames ending in
`_output.json`. The output wrapper contains `experiment_version`,
`experiment_id`, `operation`, `timestamp`, resolved `input`, raw `result`, and
sanitized `settings`. Never write secrets to experiment outputs; save
`openrouter_api_key` as `null`.

Do not reintroduce the old `scripts/run_*.py` experiment runners. If a new
experiment operation is required, add it to the explicit runner registry, create
one complete input envelope, and add focused tests.

## Evaluation principles

Use multiple evaluation layers.

- Manual retrieval inspection is allowed and encouraged at first.
- Use RAGAS for narrow RAG evaluation such as context relevance, faithfulness, response relevancy, and context recall when reference answers exist.
- Do not use RAGAS to claim that a scene is dramatically good.
- Use a structured LLM judge for actor response qualities such as source grounding, instruction following, source note use without copying, avoiding both sides of dialogue, avoiding over-explanation, and genericness risk.
- Evaluate rehearsal instructions for whether they preserve source ids, stay actor-specific, and avoid copying source fragments into actor-ready prose.
- Future app feedback can include human ratings, but the RAG Lab may start with saved JSON logs and manual review.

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

- dataclasses
- Pydantic models
- typed dictionaries

Favor explicit function boundaries over hidden global state.

Log important intermediate artifacts:

- retrieval query
- actor id and actor source corpus id
- retrieved chunk ids
- retrieved text previews
- generated rehearsal source note
- generated rehearsal instructions
- actor prompt input
- actor output
- evaluation scores

## Testing expectations

Create tests or runnable checks for:

- corpus registry writes and reads metadata
- corpus can be loaded after process restart
- retrieval returns chunks with corpus ids and chunk ids
- rehearsal source note preserves source ids
- rehearsal query generation preserves actor ids and actor source corpus ids
- rehearsal instructions preserve source ids and remain actor-specific
- actor prompt does not receive unlabelled source text
- actor prompt does not receive source text from the wrong actor corpus
- generated dialogue is not stored in corpus vector DB

## Normal verification workflow

When the local virtual environment is activated, run:

- Unit/integration tests:
  - `pytest -q`
- Lint:
  - `ruff check .`
- Type check:
  - `pyright`

Use `pyrightconfig.json` as the shared CLI and VS Code/Pylance type-checking configuration. Keep `.vscode/settings.json` aligned with that config so editor diagnostics match the normal workflow.
