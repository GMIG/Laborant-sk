# Session Viewer Runtime Design

## Context

`char_lab_session_viewer` stores durable session data in `st.session_state`:

- active `CoreSession`
- active `Settings`
- JSON editor text and version counters
- per-actor `PartialRehearsalState`
- status and error messages

Runtime commands currently call async workflows with `asyncio.run(awaitable)`:

- full rehearsal
- staged pre-read query
- staged fragment retrieval
- staged post-read instruction
- take generation

Each `asyncio.run(awaitable)` call creates a new event loop and closes it when the
button action finishes. `char_lab.llm.client` safely scopes async OpenRouter
HTTP clients by event loop, so staged session viewer clicks do not reuse the
async connection pool across clicks.

The approved direction is to create a runtime-only object that lives in
`st.session_state` alongside the active `CoreSession`. It must not be stored in
`CoreSession`, serialized into session JSON, or saved to disk.

## Goal

Add a `SessionViewerRuntime` that gives each Streamlit browser session a
long-lived async runtime for session viewer commands. Separate button clicks in
the same Streamlit session should execute on the same event loop, allowing the
existing `client.py` event-loop-scoped async HTTP client cache to be reused.

## Non-Goals

Do not add runtime resources to `CoreSession`.

Do not serialize runtime objects into session JSON.

Do not change `CoreSession` model fields, saved session files, rehearsal result
shape, or actor/session memory semantics.

Do not make all browser users share one process-global async event loop.

Do not change corpus retrieval, LLM prompt construction, rehearsal parsing, or
take sequencing behavior.

## Design

Add a small runtime module under `char_lab_session_viewer/`, for example
`runtime.py`.

It will define two focused units:

```python
class AsyncLoopRunner:
    def run(self, awaitable: Awaitable[T]) -> T
    def close(self) -> None


@dataclass
class SessionViewerRuntime:
    settings_signature: str
    loop_runner: AsyncLoopRunner
    rehearsal_service: RehearsalService
    take_manager: TakeManager

    def run(self, awaitable: Awaitable[T]) -> T
    def close(self) -> None
```

`AsyncLoopRunner` owns one background event loop thread for the current
Streamlit browser session. `run(awaitable)` submits a coroutine to that loop with
`asyncio.run_coroutine_threadsafe(awaitable, loop)` and waits for the result. This keeps the
Streamlit UI code synchronous while preserving a stable async loop across
multiple clicks.

`SessionViewerRuntime` owns services that are safe to reuse while settings are
compatible. The runtime does not own the active `CoreSession`; commands still
receive the current session explicitly.

## State Ownership

Store the runtime in `st.session_state` under a namespaced runtime-only key, for
example:

```text
{namespace}:runtime
```

`CoreSession` remains the durable data object. `SessionViewerRuntime` is an
ephemeral execution helper. It is discarded when the Streamlit session ends or
when settings change enough to require a new runtime.

The runtime lookup should live near existing viewer state helpers:

```python
def active_runtime(
    session_state: dict[str, Any],
    namespace: str,
    settings: Settings,
) -> SessionViewerRuntime
```

The helper should:

1. Compute a non-secret settings signature.
2. Return the existing runtime if its signature matches.
3. Close and replace the existing runtime if the signature changed.
4. Create a new runtime if none exists.

## Settings Signature

The settings signature should represent connection/runtime identity, not prompt
or session data. It should include:

- OpenRouter base URL
- OpenRouter API key fingerprint, not the raw key
- Ollama base URL

It should not include:

- prompt paths
- model names
- temperature
- max token counts
- scene/session data

Model and generation parameters are per-call values. They should continue to
flow through existing `LLMSettings` resolution and the `build_chat_model` call.

## UI Data Flow

Current staged button flow:

```text
button click
  -> _run_stage
  -> asyncio.run(awaitable)
  -> service call
  -> build_chat_model call
```

New staged button flow:

```text
button click
  -> runtime = state.active_runtime
  -> _run_stage with runtime
  -> runtime.run(awaitable)
  -> service call on runtime event loop
  -> build_chat_model call
```

Because all staged LLM calls for the same Streamlit browser session run on the
runtime loop, `client.py` sees the same event loop across clicks and reuses the
same async HTTP client for the same provider/base URL/API key.

`run_full_rehearsal` and `run_take` should use the same runtime runner instead
of direct `asyncio.run(awaitable)`.

## Service Construction

`SessionViewerRuntime` should construct:

- `RehearsalService(settings=settings)`
- `TakeManager(actor_service=ActorService(settings=settings))`

The command functions in `commands.py` already accept service overrides or
service arguments. Keep that shape. The page layer should pass the runtime's
service instances instead of constructing fresh services on every render.

For example, staged rehearsal should use:

```text
runtime.rehearsal_service
```

Take generation should use:

```text
runtime.rehearsal_service
runtime.take_manager
```

This keeps service construction out of `CoreSession` and out of saved session
state.

## Cleanup

`SessionViewerRuntime.close()` should stop its loop runner. Before stopping the
loop, it should close async resources that belong to that loop.

Because `char_lab.llm.client` owns the OpenRouter async client cache, add a
small cleanup hook there during implementation, such as:

```python
async def close_cached_async_clients_for_current_loop() -> None
```

The runtime can run this cleanup coroutine on its event loop before stopping.
This avoids leaving stale event-loop-scoped async HTTP clients in the global
cache after settings changes or explicit runtime replacement.

If Streamlit does not provide a reliable shutdown hook for browser-session end,
the runtime should at least close when settings change or when explicit state
reset paths replace the runtime.

## Error Handling

Exceptions raised by runtime commands should surface exactly as they do now.
`runtime.run(awaitable)` should re-raise exceptions from the submitted coroutine so
existing `try/except Exception` blocks in `session_page.py` can continue to call
`state.set_error(message)`.

If the loop runner has been closed, `runtime.run(awaitable)` should raise a clear
runtime error rather than silently creating a second loop.

If settings change while an operation is already running, avoid interrupting the
running operation. Runtime replacement can happen on the next command/render.

## Testing

Add focused tests for the runtime layer:

- `AsyncLoopRunner.run(awaitable)` runs multiple coroutines on the same event loop.
- `AsyncLoopRunner.run(awaitable)` re-raises coroutine exceptions.
- `SessionViewerRuntime.close()` prevents later use.
- `active_runtime` reuses the runtime when the settings signature matches.
- `active_runtime` closes and replaces the runtime when the settings
  signature changes.

Update session page tests to verify command execution uses the runtime runner
instead of `asyncio.run(awaitable)` directly. These tests can use fake runtime objects
to avoid real threads where possible.

Keep existing command tests focused on command behavior; they do not need to
own runtime-loop behavior.

## Expected Behavior

After implementation:

- Clicking "Generate pre-read query" creates or reuses the viewer runtime.
- Clicking "Generate post-read instruction" in the same browser session uses
  the same runtime event loop.
- The OpenRouter async client cache in `client.py` can reuse the same async HTTP
  client across those clicks when provider/base URL/API key match.
- Loading or editing `CoreSession` data does not serialize or alter runtime
  resources.
- Changing provider connection settings replaces the runtime and its loop.
