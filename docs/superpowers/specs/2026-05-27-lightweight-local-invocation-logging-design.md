# Lightweight Local Invocation Logging Design

**Date:** 2026-05-27

## Goal

Add concise local operational visibility for Character Lab without adding an
external tracing service or logging prompt and dialogue content. The primary
requirement is visibility into every chat-model invocation and every current
ProducerAgent tool execution. The secondary requirement is enough setup and
workflow logging to understand which configuration and expensive operations
were active when a run succeeded or failed.

## Constraints

- Use local Python logging only; do not require LangSmith or another service.
- Keep the implementation small and aligned with existing service ownership.
- Preserve existing `ProducerToolEvent` behavior used by the runtime UI.
- Do not store logging data in corpus stores, session memory, or experiment
  output wrappers.
- Do not log API keys, full prompts, model responses, dialogue, retrieved
  fragment text, retrieval queries, director instructions, or raw tool
  arguments at `INFO`.
- Keep `storylab/rag_lab/run_logger.py` focused on experiment artifact
  persistence rather than runtime observability.

## Current State

Generative model calls occur in four paths:

| Operation | Current owner |
| --- | --- |
| Rehearsal pre-read query generation | `RehearsalService.generate_pre_read_query()` |
| Rehearsal post-read instruction generation | `RehearsalService.generate_post_read_instruction()` |
| Actor turn generation | `ActorService.generate_turn()` |
| ProducerAgent decision loop | `ProducerAgent.ainvoke()` / LangChain agent app |

`ProducerAgent` already owns real runtime tool events for `start_rehearsal`,
`run_take`, and `save_session`. It currently also writes tool invocation log
messages containing raw tool arguments; `run_take` arguments can contain a
director instruction and should no longer be logged verbatim.

Corpus ingestion and similarity search use Chroma and embedding objects
directly. The current retrieval path is not a LangChain `BaseRetriever`
invocation, and the installed LangChain callback interface does not provide
embedding lifecycle callbacks.

## Decision

Implement a small hybrid logging design:

1. Add one local LangChain `AsyncCallbackHandler` implementation for chat-model
   start, completion, and error events.
2. Attach that callback with safe metadata to every generative model call,
   including nested model calls made by the ProducerAgent agent app.
3. Keep `ProducerToolEvent` as the authoritative tool-execution mechanism and
   emit concise safe Python logs from its existing start/end path.
4. Add ordinary Python logs at a small number of StoryLab-owned workflow
   boundaries: configuration summary, corpus ingestion, retrieval summary,
   session persistence, rehearsal, and take generation.
5. Log embedding backend selection and enclosing corpus-operation outcomes
   rather than individual embedding calls.

This provides model-level visibility using the LangChain mechanism designed for
it, while retaining explicit domain lifecycle logs for operations LangChain
does not own.

## Components

### Local Logging Module

Add a small runtime-observability module, separate from experiment persistence,
for:

- `LocalInvocationCallback`, derived from
  `langchain_core.callbacks.AsyncCallbackHandler`.
- A helper that produces LangChain invocation configuration containing one
  callback instance and safe operation metadata.
- A helper for emitting a sanitized `config.ready` summary at application
  entry points.

`LocalInvocationCallback` observes only chat model lifecycle methods:

- `on_chat_model_start`
- `on_llm_end`
- `on_llm_error`

It retains only transient start times and safe metadata indexed by LangChain
`run_id`, permitting concurrent actor rehearsals without mixing durations or
identities. It does not inspect or log message content or generated content.

### Model Invocation Metadata

Each model call supplies explicit safe metadata because model serialization
alone is not sufficient to identify StoryLab purpose or resolved per-actor
settings.

| Phase | Metadata |
| --- | --- |
| `rehearsal_pre_read` | `phase`, `actor_id`, `corpus_id`, `provider`, `model` |
| `rehearsal_post_read` | `phase`, `actor_id`, `corpus_id`, `provider`, `model` |
| `actor_turn` | `phase`, `actor_id`, `provider`, `model` |
| `producer_agent` | `phase`, `session_id`, `provider`, `model` |

The callback emits:

```text
INFO llm.start phase=actor_turn actor_id=fekla provider=ollama model=llama3.2
INFO llm.end phase=actor_turn actor_id=fekla duration_ms=622
WARNING llm.error phase=actor_turn actor_id=fekla duration_ms=622 error=TimeoutError
```

On completion, include token usage only when it is exposed by LangChain
response metadata without parsing content. Absence of token data is normal.

### Application Lifecycle Logs

Add ordinary Python logging only at these boundaries:

| Event | Level | Owner | Safe fields |
| --- | --- | --- | --- |
| `config.ready` | `INFO` | runnable entry points / locked Streamlit runtime startup | model/provider names, embedding backend, runs directory, concurrency limits, `openrouter_key_present` boolean |
| `corpus.ingest.start` | `INFO` | `CorpusService.create_corpus()` | resolved corpus id, chunk size/overlap, caps, cleaning enabled, embedding backend |
| `corpus.ingest.end` | `INFO` | `CorpusService.create_corpus()` | corpus id, chunk count, embedding backend, duration |
| `corpus.ingest.error` | `WARNING` | `CorpusService.create_corpus()` | corpus id when available, exception type, duration |
| `retrieval.end` | `INFO` | `RehearsalService.retrieve_rehearsal_fragments()` | actor id, corpus id, category/query count, `top_k`, selected chunk count, duration |
| `retrieval.error` | `WARNING` | `RehearsalService.retrieve_rehearsal_fragments()` | actor id, corpus id, exception type, duration |
| `session.load` | `INFO` | `SessionService.create_from_json_file()` | session id, status, source path |
| `session.save` | `INFO` | `SessionService.save_to_json_file()` | session id, status, destination path |
| `rehearsal.start/end/error` | `INFO` / `WARNING` | `SessionService.start_rehearsal()` | session id, actor count, effective retrieval settings, duration/outcome |
| `take.start/end/error` | `INFO` / `WARNING` | `SessionService.run_take()` | session id, scene id, max turns, duration/outcome |

The log surface intentionally avoids individual actor-turn workflow logs
outside the model callback: `llm.*` already provides that signal, while
accepted dialogue is already represented in session behavior and UI events.

### Producer Tool Logging

Keep the current tools and event sink unchanged. Modify logging around existing
tool event emission so it reports execution without reporting inputs that may
contain creative content.

```text
INFO tool.start name=run_take session_id=session_01
INFO tool.end name=run_take session_id=session_01 outcome=completed
WARNING tool.end name=save_session session_id=session_01 outcome=error error=ValueError
```

Safe additional fields may include `max_turns` or the normalized save filename.
Do not log `director_instruction`, returned dialogue, or arbitrary argument
dictionaries.

## Configuration And Output

Default output is standard Python console logging with concise `key=value`
messages. The single control is a startup `--log-level` argument. Its default
is `WARNING`, so failure logs are visible while routine operational logs remain
off. Passing `--log-level INFO` enables the concise lifecycle visibility
described in this design. `DEBUG` remains available for future additional
diagnostics but does not require any additional data to be logged in this
change.

No new JSON log files, database tables, environment variables, settings
sections, or in-app logging toggles are required. Log level is deliberately not
stored in tracked `settings.json`: it is a temporary runtime diagnostic choice,
not an application model or corpus default.

Scripts that should visibly emit operational `INFO` messages configure the
standard logger at their executable boundary and accept `--log-level`:

- `scripts/ingest_corpus.py`
- `scripts/run_experiment.py`
- `scripts/run_session.py`
- `scripts/run_producer_agent.py` (retain and generalize its existing logging
  setup)

The Streamlit app accepts the same script argument at server startup and
configures logging from it without adding a UI control. For example:

```powershell
.\.venv\Scripts\streamlit.exe run char_lab_streamlit\app.py -- --log-level INFO
```

The app logs `config.ready` when a runtime session is locked and started,
rather than on each app rerun. A startup flag controls the process-level
console logs consistently for that Streamlit server run; it does not attempt
to switch log levels from individual browser sessions.

`config.ready` reveals whether an OpenRouter credential is available only as a
boolean. It never prints the credential value.

## Data Flow

### Direct Model Invocation

```text
ActorService or RehearsalService
  -> resolves effective LLM settings
  -> builds callback config with phase and safe identifiers
  -> chat.ainvoke(messages, config=callback_config)
  -> LocalInvocationCallback logs llm.start / llm.end or llm.error
```

### ProducerAgent Invocation

```text
ProducerAgent.ainvoke(user_input)
  -> agent_app.ainvoke(..., config=callback_config)
  -> callback logs ProducerAgent model decision calls
  -> executed tool retains ProducerToolEvent behavior
  -> tool-event logging reports safe tool lifecycle
  -> session/rehearsal/take services emit enclosing operation summaries
```

### Corpus Operations

```text
CorpusService.create_corpus(...)
  -> corpus.ingest.start
  -> split and embed through current Chroma path
  -> corpus.ingest.end or corpus.ingest.error

RehearsalService.retrieve_rehearsal_fragments(...)
  -> current Chroma similarity searches and embedding work
  -> retrieval.end or retrieval.error
```

The retrieval implementation is not changed merely to make it generate
LangChain retriever callbacks.

## Error Handling

- Logging must never change success or failure behavior of an operation.
- Callback logging failures must not fail a model invocation.
- Routine error logs contain the exception class and operation metadata, not
  arbitrary exception messages that could echo request or provider content.
- Operation error logs are emitted before the original exception is propagated
  or handled through existing behavior.

## Implementation Scope

Expected touched areas are limited to:

- one small runtime logging/callback module under `storylab/rag_lab/`;
- model invocation sites in `actor_service.py`, `rehearsal.py`, and
  `producer_agent.py`;
- lifecycle boundaries in `corpus_service.py` and `session_service.py`;
- executable logging setup in affected scripts and Streamlit runtime startup;
- focused tests for callback output, sanitization, and lifecycle log events.

No changes are needed to session models, experiment output schemas, corpus
storage formats, prompt files, or the runtime UI event contract.

## Testing

Add focused tests covering:

- callback start/end output contains phase and safe metadata and omits messages
  and model output;
- callback error output is concise and does not alter exception behavior;
- concurrent callback runs match each end/error duration to the correct
  metadata;
- direct model call paths pass callback configuration with the expected phase;
- ProducerAgent tool logging does not include `director_instruction`;
- configuration summary does not expose API-key values;
- CLI and Streamlit startup argument parsing select `WARNING` by default and
  enable routine logs at `INFO`;
- lifecycle logs are emitted for corpus ingestion, retrieval, session
  persistence, rehearsal, and take orchestration without logging source or
  dialogue content.

Run the normal verification workflow:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
ruff check .
pyright
```

## Acceptance Criteria

- Every generative model call emits a local start log and either completion or
  error log when `INFO` logging is enabled.
- Every current ProducerAgent tool execution emits safe local start and outcome
  logs while preserving existing runtime tool events.
- Startup and critical corpus/session workflow operations emit concise local
  summary logs.
- Routine logs are off by default and enabled through the startup
  `--log-level INFO` argument, including Streamlit invocation through
  `streamlit run ... -- --log-level INFO`.
- Routine `INFO` logs never contain secrets, prompt text, response/dialogue
  text, retrieved source text, retrieval queries, or director instructions.
- No hosted tracing service or additional persisted log artifact is required.
