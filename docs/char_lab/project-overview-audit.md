# Project Overview and External Code Quality Audit

## Scope

This audit reviews the current working-tree code for Character Lab, focusing on project purpose, runtime architecture, important technical decisions, and code quality risks. It is based on repository inspection plus the standard local checks (`pytest`, `ruff`, and `pyright`).

## Project overview

Character Lab is a source-grounded RAG rehearsal room for literary character improvisation. The system ingests public-domain text corpora, retrieves character-relevant fragments, converts those fragments into playable rehearsal instructions, and uses those instructions to generate short multi-actor dialogue takes.

Main user-facing paths:

- **Streamlit UI** in `packages/char-lab/src/char_lab_streamlit/` for configuring two actors, scene setup, session loading, ProducerAgent chat, live tool status, and dialogue display.
- **CLI scripts** in `scripts/` for corpus ingestion, experiment execution, ProducerAgent sessions, and session operations.
- **Core runtime package** in `packages/char-lab/src/char_lab/` for settings, corpora, retrieval, rehearsal, actor turns, take generation, session lifecycle, logging, and ProducerAgent tool orchestration.

## Runtime architecture outline

1. **Corpus ingestion**
   - `CorpusService.create_corpus()` validates a text source, optionally cleans Gutenberg-style text, splits it into chunks, writes `source.txt`, `chunks.jsonl`, and `corpus_info.json`, and builds a local Chroma vector store.
   - `CorpusRegistry` owns file-based corpus metadata discovery and loading.
   - Embeddings use OpenAI-compatible remote embeddings when configured, otherwise `DeterministicHashEmbeddings` provides an offline smoke-test fallback.

2. **Rehearsal phase**
   - `RehearsalService.generate_pre_read_query()` asks an LLM for actor-specific retrieval queries.
   - `retrieve_rehearsal_fragments()` retrieves separately from the actor's selected corpus.
   - `generate_post_read_instruction()` transforms retrieved fragments into actor rehearsal instructions and keeps source references.
   - `ActorRehearsalResult` validates provenance: actor ids, corpus ids, query provenance, and supporting source references must match.

3. **Session lifecycle**
   - `CoreSession` is the central Pydantic session model with statuses `draft`, `ready`, and `take_completed`.
   - `SessionService` loads/saves JSON sessions, migrates legacy rehearsal payloads, starts/restarts rehearsal, and runs takes.
   - Current persistence is local JSON under `runs/sessions/`.

4. **Take generation**
   - `TakeManager.run_take()` alternates through configured actors for `max_turns`.
   - `ActorService.generate_turn()` builds a system prompt from the static actor prompt file and a separate human message containing runtime scene, rehearsal instruction, recent dialogue, and director instruction.
   - Actor output is parsed into `ACTION:` and `LINE:` fields.

5. **ProducerAgent orchestration**
   - `ProducerAgent` wraps a LangChain tool-calling agent with a small explicit tool surface: `start_rehearsal`, `run_take`, and `save_session`.
   - Runtime tool events are emitted through `RuntimeEventSink`, allowing the UI to show real tool status and live dialogue without inferring backend state from user text.
   - The agent guards against more than one tool call per user invocation.

6. **Experiment runner**
   - `scripts/run_experiment.py` uses an explicit operation registry for approved operations.
   - Inputs are complete operation envelopes, may reference previous outputs, and outputs are wrapped with sanitized settings.

7. **Streamlit UI**
   - `char_lab_streamlit/state.py` maps session-state form fields to domain models.
   - `app.py` starts ProducerAgent invocations in a background thread and uses a queue to stream tool events and actor turns back into the UI.
   - `components.py` renders the setup sidebar, session info, ProducerAgent chat, and dialogue panel.

## Most important architecture decisions

- **Pydantic models are the domain contract.** Validation and JSON serialization are centralized in `packages/char-lab/src/char_lab/models.py`.
- **Corpus data is kept separate from generated dialogue.** Retrieved source chunks, rehearsal instructions, take dialogue, and session artifacts have distinct models and paths.
- **Actor corpus ownership is explicit.** Rehearsal retrieval runs per actor and provenance preserves both `actor_id` and `corpus_id`.
- **Prompt files are static system prompts.** Runtime values are supplied separately in human messages rather than by mutating prompt files.
- **Context assembly stays near the service that uses it.** There is no broad `ContextManager`; formatting helpers are local and thin.
- **Tool use is ProducerAgent-only.** Actor turn generation does not bind tools; current actor output is constrained to dialogue/action text.
- **Async operations use bounded concurrency.** `AsyncLimits` controls actor rehearsals, retrievals, and ingestions; blocking Chroma work runs in worker threads.
- **Embedded local Chroma is used for vector storage.** Per-store in-process locks reduce local file-handle contention.
- **Settings separate secrets from non-secret defaults.** API keys come from `.env`/environment; `settings.json` contains paths, model names, prompts, and limits.
- **Experiment execution is deliberately constrained.** An explicit operation registry avoids unrestricted service dispatch.
- **Local runtime logging is sanitized.** Lifecycle logs omit prompts, generated text, retrieved source text, director instructions, and API keys.

## Code quality audit

### Verification results

Current local checks pass:

- `pytest -q`: 167 passed, 1 dependency warning
- `ruff check .`: passed
- `pyright`: 0 errors, 0 warnings

Approximate code size:

- Production/scripts/UI: 27 Python files, about 5.6k lines
- Tests: 21 Python files, about 6.6k lines
- Largest production files: `components.py`, `producer_agent.py`, `state.py`, `rehearsal.py`, `session_service.py`

### Strengths

- Strong baseline quality gates: tests, lint, and type checks are all passing.
- Good separation between domain models, services, scripts, prompts, UI, and tests.
- Domain invariants are actively validated, especially rehearsal provenance and session result ownership.
- External LLM/model setup fails fast when required settings or keys are missing.
- Secrets handling is careful: API keys are environment-driven and experiment output sanitizes `openrouter_api_key`.
- The experiment runner and ProducerAgent use explicit, narrow operation/tool surfaces.
- The code includes backward-compatible migrations for legacy settings and session shapes.
- Test volume is healthy relative to production code size.

### Main risks and improvement areas

- **Dependency reproducibility:** `requirements.txt` is mostly unpinned, so future installs may drift.
- **Growing orchestration classes:** `ProducerAgent`, `SessionService`, `RehearsalService`, and Streamlit state/components are becoming large. They are still readable, but future changes should avoid adding more responsibilities to these classes.
- **LLM output parsing is brittle by nature:** actor turns rely on regex parsing of `ACTION:`/`LINE:`, and pre-read query parsing extracts JSON from raw model text. Structured output parsers or retry/repair paths would improve resilience.
- **Provider abstraction is uneven:** actor turns support OpenRouter and Ollama, but rehearsal and ProducerAgent paths are OpenRouter-only.
- **File-based persistence is simple but limited:** JSON files and local Chroma are appropriate for the lab stage, but concurrent multi-process use, schema versioning, and artifact retention will need more explicit policy if this becomes multi-user or production-like.
- **Docs/UML appear partly stale:** some UML fields do not match the current models, so architecture docs should be treated as historical/aspirational unless updated.
- **Generated artifacts are present in the repository tree:** corpora, experiment outputs, and saved sessions are useful for experiments but can make repository state noisy if not intentionally curated as fixtures.
- **Hard input limits are partly optional:** ingestion supports `max_chunks` and `max_chars`, but stricter configured defaults would reduce accidental large local runs.
- **Chroma locking is process-local:** the current lock helps inside one Python process but does not prevent cross-process vector-store contention.

## Recommended next steps

1. Add dependency pinning or a lock file for repeatable installs.
2. Update UML/docs to match current `CoreSession`, `ActorRehearsalResult`, and take/session behavior.
3. Introduce structured LLM output validation and retry/repair for actor turns and rehearsal query generation.
4. Keep refactors small, but split future ProducerAgent/UI additions into focused helpers rather than extending large methods.
5. Decide which generated corpora/runs are fixtures and ignore or archive the rest.
6. Add configured hard caps for corpus size/chunk count where possible.
7. If non-OpenRouter rehearsal/producer models are desired, extend provider selection consistently beyond actor turns.

Overall, the project is in good shape for an active research/prototype codebase: the architecture is explicit, tests are strong, and safety boundaries are visible. The largest concerns are future maintainability and reproducibility rather than immediate correctness failures.
