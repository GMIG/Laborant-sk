# Session Viewer Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a per-Streamlit-session runtime that keeps session viewer async commands on one reusable event loop so cached OpenRouter async clients can be reused across staged clicks.

**Architecture:** `char_lab_session_viewer.runtime` owns the ephemeral event loop runner and reusable service objects. `char_lab_session_viewer.state` stores one `SessionViewerRuntime` per namespaced Streamlit session and replaces it when provider connection settings change. `session_page.py` stays synchronous, but delegates async command execution to `runtime.run(...)` instead of creating a new event loop per button click.

**Tech Stack:** Python 3.12, asyncio, threading, Streamlit session state, LangChain chat model wrappers, pytest, ruff, pyright

---

## File Structure

- Create `char_lab_session_viewer/runtime.py`
  - Owns `AsyncLoopRunner`, `SessionViewerRuntime`, `session_viewer_runtime_signature`, and `build_session_viewer_runtime`.
  - Does not import Streamlit and does not reference `CoreSession`.

- Modify `char_lab/llm/client.py`
  - Adds `close_cached_async_clients_for_current_loop()` so the session viewer runtime can close async OpenRouter clients that belong to the runtime loop before stopping it.
  - Keeps existing sync client cache behavior unchanged.

- Modify `char_lab_session_viewer/state.py`
  - Adds `RUNTIME_KEY`.
  - Adds `active_runtime(session_state, namespace, settings)` for lazy runtime creation, reuse, and replacement.

- Modify `char_lab_session_viewer/session_page.py`
  - Removes direct `asyncio.run(...)` calls.
  - Uses `state.active_runtime(...)` and runtime-owned `RehearsalService` / `TakeManager` instances for full rehearsal, staged rehearsal, and take generation.

- Modify `tests/llm/test_client.py`
  - Covers cleanup of cached async OpenRouter clients for the current event loop.

- Create `tests/session_viewer/test_runtime.py`
  - Covers stable event loop reuse, exception propagation, closed-runtime behavior, and runtime signature semantics.

- Modify `tests/session_viewer/test_viewer_state.py`
  - Covers runtime reuse and replacement in namespaced session state.

- Modify `tests/session_viewer/test_session_page.py`
  - Covers staged command delegation to the runtime runner and guards against reintroducing direct `asyncio.run(...)` in the page module.

---

### Task 1: Add LLM Async Client Cleanup Hook

**Files:**
- Modify: `char_lab/llm/client.py`
- Modify: `tests/llm/test_client.py`

- [ ] **Step 1: Write the failing cleanup test**

Add `close_cached_async_clients_for_current_loop` to the import list in `tests/llm/test_client.py`:

```python
from char_lab.llm.client import (
    build_chat_model,
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
    close_cached_async_clients_for_current_loop,
)
```

Add this test after `test_build_chat_model_uses_separate_async_clients_for_separate_event_loops`:

```python
def test_close_cached_async_clients_for_current_loop_closes_and_removes_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_client_cache()
    async_clients: list[FakeAsyncClient] = []
    sync_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class FakeAsyncClient:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> FakeAsyncClient:
        client = FakeAsyncClient()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def scenario() -> None:
        settings = _settings(tmp_path, api_key="test-key")
        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(model="model-a"),
        )
        assert len(async_clients) == 1

        await close_cached_async_clients_for_current_loop()
        assert async_clients[0].closed is True

        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(model="model-a"),
        )

    asyncio.run(scenario())

    assert len(sync_clients) == 1
    assert len(async_clients) == 2
    assert async_clients[1].closed is False
```

- [ ] **Step 2: Run the focused client test and confirm it fails**

Run:

```powershell
python -m pytest tests/llm/test_client.py::test_close_cached_async_clients_for_current_loop_closes_and_removes_clients -q
```

Expected: FAIL with an import error for `close_cached_async_clients_for_current_loop`.

- [ ] **Step 3: Implement the cleanup hook**

Add `inspect` to the imports in `char_lab/llm/client.py`:

```python
import inspect
```

Add this function after `_cached_openrouter_http_clients`:

```python
async def close_cached_async_clients_for_current_loop() -> None:
    loop = asyncio.get_running_loop()
    clients: list[Any] = []
    with _OPENROUTER_CONNECTIONS_LOCK:
        for resources in _OPENROUTER_CONNECTIONS.values():
            loop_ids = [
                loop_id
                for loop_id, scoped_client in resources.http_async_clients.items()
                if scoped_client.loop_ref() is loop
            ]
            for loop_id in loop_ids:
                clients.append(resources.http_async_clients.pop(loop_id).client)

    for client in clients:
        close = getattr(client, "aclose", None)
        if close is None:
            continue
        result = close()
        if inspect.isawaitable(result):
            await result
```

- [ ] **Step 4: Run the focused client test and confirm it passes**

Run:

```powershell
python -m pytest tests/llm/test_client.py::test_close_cached_async_clients_for_current_loop_closes_and_removes_clients -q
```

Expected: PASS.

- [ ] **Step 5: Run all client tests**

Run:

```powershell
python -m pytest tests/llm/test_client.py -q
```

Expected: all tests in `tests/llm/test_client.py` pass.

- [ ] **Step 6: Commit the cleanup hook**

Run:

```powershell
git add char_lab/llm/client.py tests/llm/test_client.py
git commit -m "feat: add llm async client cleanup hook"
```

Expected: commit succeeds with only those two paths staged.

---

### Task 2: Create Session Viewer Runtime Module

**Files:**
- Create: `char_lab_session_viewer/runtime.py`
- Create: `tests/session_viewer/test_runtime.py`

- [ ] **Step 1: Write runtime tests**

Create `tests/session_viewer/test_runtime.py` with this content:

```python
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab.models import LLMSettings
from char_lab_session_viewer.runtime import (
    AsyncLoopRunner,
    build_session_viewer_runtime,
    session_viewer_runtime_signature,
)


def _settings(tmp_path: Path, *, api_key: str | None = "test-key") -> Settings:
    return Settings(
        project_root=tmp_path,
        runs_dir=tmp_path / "runs",
        openrouter_api_key=api_key,
        openrouter_base_url="https://openrouter.example/v1",
        ollama_base_url="http://ollama.example:11434",
        actor_turn=LLMSettings(model="actor-model", temperature=0.1),
    )


def test_async_loop_runner_reuses_one_event_loop() -> None:
    runner = AsyncLoopRunner()
    try:

        async def loop_id() -> int:
            return id(asyncio.get_running_loop())

        first = runner.run(loop_id())
        second = runner.run(loop_id())
    finally:
        runner.close()

    assert first == second


def test_async_loop_runner_reraises_coroutine_exceptions() -> None:
    runner = AsyncLoopRunner()
    try:

        async def fail() -> None:
            raise ValueError("runtime failed")

        with pytest.raises(ValueError, match="runtime failed"):
            runner.run(fail())
    finally:
        runner.close()


def test_session_viewer_runtime_close_prevents_later_use(tmp_path: Path) -> None:
    runtime = build_session_viewer_runtime(_settings(tmp_path))
    runtime.close()

    async def noop() -> str:
        return "ok"

    with pytest.raises(RuntimeError, match="session viewer runtime is closed"):
        runtime.run(noop())


def test_session_viewer_runtime_signature_uses_connection_identity_only(
    tmp_path: Path,
) -> None:
    base = _settings(tmp_path)
    generation_change = base.model_copy(
        update={
            "actor_turn": LLMSettings(
                model="other-actor-model",
                temperature=0.9,
                max_tokens=123,
            )
        }
    )
    base_url_change = base.model_copy(
        update={"openrouter_base_url": "https://other-openrouter.example/v1"}
    )
    key_change = base.model_copy(update={"openrouter_api_key": "other-key"})
    ollama_change = base.model_copy(
        update={"ollama_base_url": "http://other-ollama.example:11434"}
    )

    assert session_viewer_runtime_signature(base) == session_viewer_runtime_signature(
        generation_change
    )
    assert session_viewer_runtime_signature(base) != session_viewer_runtime_signature(
        base_url_change
    )
    assert session_viewer_runtime_signature(base) != session_viewer_runtime_signature(
        key_change
    )
    assert session_viewer_runtime_signature(base) != session_viewer_runtime_signature(
        ollama_change
    )
```

- [ ] **Step 2: Run runtime tests and confirm they fail**

Run:

```powershell
python -m pytest tests/session_viewer/test_runtime.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'char_lab_session_viewer.runtime'`.

- [ ] **Step 3: Implement `runtime.py`**

Create `char_lab_session_viewer/runtime.py` with this content:

```python
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, TypeVar

from char_lab.config import Settings
from char_lab.llm.client import close_cached_async_clients_for_current_loop
from char_lab.services.actor import ActorService
from char_lab.services.rehearsal import RehearsalService
from char_lab.services.take import TakeManager


T = TypeVar("T")


async def _await_result(awaitable: Awaitable[T]) -> T:
    return await awaitable


def _close_unsubmitted_awaitable(awaitable: Awaitable[Any]) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


def _secret_fingerprint(value: str | None) -> str:
    if not value:
        return "missing"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def session_viewer_runtime_signature(settings: Settings) -> str:
    payload = {
        "openrouter_api_key": _secret_fingerprint(settings.openrouter_api_key),
        "openrouter_base_url": settings.openrouter_base_url,
        "ollama_base_url": settings.ollama_base_url,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AsyncLoopRunner:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="char-lab-session-viewer-runtime",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        if self._loop is None:
            raise RuntimeError("session viewer runtime loop did not start")

    @property
    def closed(self) -> bool:
        return self._closed

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

    def run(self, awaitable: Awaitable[T]) -> T:
        loop = self._loop
        if self._closed or loop is None:
            _close_unsubmitted_awaitable(awaitable)
            raise RuntimeError("session viewer runtime is closed")
        future = asyncio.run_coroutine_threadsafe(_await_result(awaitable), loop)
        return future.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout=5)


@dataclass
class SessionViewerRuntime:
    settings_signature: str
    loop_runner: AsyncLoopRunner
    rehearsal_service: RehearsalService
    take_manager: TakeManager

    def run(self, awaitable: Awaitable[T]) -> T:
        return self.loop_runner.run(awaitable)

    def close(self) -> None:
        try:
            if not self.loop_runner.closed:
                self.loop_runner.run(close_cached_async_clients_for_current_loop())
        finally:
            self.loop_runner.close()


def build_session_viewer_runtime(settings: Settings) -> SessionViewerRuntime:
    return SessionViewerRuntime(
        settings_signature=session_viewer_runtime_signature(settings),
        loop_runner=AsyncLoopRunner(),
        rehearsal_service=RehearsalService(settings=settings),
        take_manager=TakeManager(actor_service=ActorService(settings=settings)),
    )
```

- [ ] **Step 4: Run runtime tests and confirm they pass**

Run:

```powershell
python -m pytest tests/session_viewer/test_runtime.py -q
```

Expected: all tests in `tests/session_viewer/test_runtime.py` pass.

- [ ] **Step 5: Commit the runtime module**

Run:

```powershell
git add char_lab_session_viewer/runtime.py tests/session_viewer/test_runtime.py
git commit -m "feat: add session viewer runtime"
```

Expected: commit succeeds with only those two paths staged.

---

### Task 3: Store Runtime In Session Viewer State

**Files:**
- Modify: `char_lab_session_viewer/state.py`
- Modify: `tests/session_viewer/test_viewer_state.py`

- [ ] **Step 1: Write state tests for runtime reuse and replacement**

Add these imports to `tests/session_viewer/test_viewer_state.py`:

```python
from collections.abc import Awaitable
from typing import cast

import pytest

from char_lab_session_viewer.runtime import (
    SessionViewerRuntime,
    session_viewer_runtime_signature,
)
```

Add this helper class after `_session`:

```python
class FakeLoopRunner:
    def __init__(self) -> None:
        self.closed = False

    def run(self, awaitable: Awaitable[Any]) -> None:
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()

    def close(self) -> None:
        self.closed = True
```

Add these tests after `test_initialize_viewer_state_sets_defaults`:

```python
def test_active_runtime_reuses_runtime_for_matching_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)
    created: list[SessionViewerRuntime] = []

    def fake_build_runtime(settings: Settings) -> SessionViewerRuntime:
        runtime = SessionViewerRuntime(
            settings_signature=session_viewer_runtime_signature(settings),
            loop_runner=cast(Any, FakeLoopRunner()),
            rehearsal_service=cast(Any, object()),
            take_manager=cast(Any, object()),
        )
        created.append(runtime)
        return runtime

    monkeypatch.setattr(
        "char_lab_session_viewer.state.build_session_viewer_runtime",
        fake_build_runtime,
    )

    first = active_runtime(session_state, "viewer", settings)
    second = active_runtime(session_state, "viewer", settings.model_copy(deep=True))

    assert first is second
    assert created == [first]
    assert session_state["viewer:runtime"] is first


def test_active_runtime_closes_and_replaces_runtime_when_signature_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)
    created: list[SessionViewerRuntime] = []

    def fake_build_runtime(settings: Settings) -> SessionViewerRuntime:
        runtime = SessionViewerRuntime(
            settings_signature=session_viewer_runtime_signature(settings),
            loop_runner=cast(Any, FakeLoopRunner()),
            rehearsal_service=cast(Any, object()),
            take_manager=cast(Any, object()),
        )
        created.append(runtime)
        return runtime

    monkeypatch.setattr(
        "char_lab_session_viewer.state.build_session_viewer_runtime",
        fake_build_runtime,
    )

    first = active_runtime(session_state, "viewer", settings)
    replacement_settings = settings.model_copy(
        update={"ollama_base_url": "http://other-ollama.example:11434"}
    )
    second = active_runtime(session_state, "viewer", replacement_settings)

    assert second is not first
    assert created == [first, second]
    assert cast(FakeLoopRunner, first.loop_runner).closed is True
    assert session_state["viewer:runtime"] is second
```

Add `active_runtime` to the import list from `char_lab_session_viewer.state`.

- [ ] **Step 2: Run state tests and confirm they fail**

Run:

```powershell
python -m pytest tests/session_viewer/test_viewer_state.py -q
```

Expected: FAIL with an import error for `active_runtime`.

- [ ] **Step 3: Implement state helper**

Add these imports to `char_lab_session_viewer/state.py`:

```python
from char_lab_session_viewer.runtime import (
    SessionViewerRuntime,
    build_session_viewer_runtime,
    session_viewer_runtime_signature,
)
```

Add this constant next to the other state keys:

```python
RUNTIME_KEY = "runtime"
```

Add this function after `active_settings`:

```python
def active_runtime(
    session_state: dict[str, Any],
    namespace: str,
    settings: Settings,
) -> SessionViewerRuntime:
    key = namespace_key(namespace, RUNTIME_KEY)
    signature = session_viewer_runtime_signature(settings)
    existing = session_state.get(key)
    if existing is None:
        runtime = build_session_viewer_runtime(settings)
        session_state[key] = runtime
        return runtime
    if not isinstance(existing, SessionViewerRuntime):
        raise TypeError("viewer runtime state is not a SessionViewerRuntime")
    if existing.settings_signature == signature:
        return existing
    existing.close()
    runtime = build_session_viewer_runtime(settings)
    session_state[key] = runtime
    return runtime
```

- [ ] **Step 4: Run state tests and confirm they pass**

Run:

```powershell
python -m pytest tests/session_viewer/test_viewer_state.py -q
```

Expected: all tests in `tests/session_viewer/test_viewer_state.py` pass.

- [ ] **Step 5: Commit session state runtime ownership**

Run:

```powershell
git add char_lab_session_viewer/state.py tests/session_viewer/test_viewer_state.py
git commit -m "feat: store session viewer runtime in state"
```

Expected: commit succeeds with only those two paths staged.

---

### Task 4: Wire Session Page Commands To Runtime

**Files:**
- Modify: `char_lab_session_viewer/session_page.py`
- Modify: `tests/session_viewer/test_session_page.py`

- [ ] **Step 1: Write page tests for runtime delegation**

Add these imports to `tests/session_viewer/test_session_page.py`:

```python
from collections.abc import Awaitable
from typing import Any

from char_lab_session_viewer import session_page as page_module
from char_lab_session_viewer import state
from char_lab_session_viewer.commands import PartialRehearsalState
```

Add this helper class after `FakeUpload`:

```python
class FakeRuntime:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, awaitable: Awaitable[Any]) -> PartialRehearsalState:
        self.calls += 1
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        return PartialRehearsalState(error="from-runtime")
```

Add these tests after `test_render_session_page_keeps_session_json_controls_visible`:

```python
def test_run_stage_uses_runtime_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    session_state: dict[str, Any] = {state.namespace_key("viewer", state.PARTIALS_KEY): {}}
    runtime = FakeRuntime()

    async def make_partial() -> PartialRehearsalState:
        return PartialRehearsalState(error="direct-await")

    monkeypatch.setattr(page_module, "_session_state", lambda: session_state)

    page_module._run_stage(
        "viewer",
        "actor-a",
        runtime,
        make_partial(),
        "Stage completed.",
    )

    assert runtime.calls == 1
    assert session_state["viewer:partials"]["actor-a"].error == "from-runtime"
    assert session_state["viewer:last_status"] == "Stage completed."


def test_session_page_does_not_call_asyncio_run_directly() -> None:
    source = inspect.getsource(page_module)

    assert "asyncio.run" not in source
```

- [ ] **Step 2: Run page tests and confirm they fail**

Run:

```powershell
python -m pytest tests/session_viewer/test_session_page.py -q
```

Expected: FAIL because `_run_stage` does not accept a runtime argument and `session_page.py` still contains `asyncio.run`.

- [ ] **Step 3: Replace direct event loop calls in `session_page.py`**

Remove these imports from `char_lab_session_viewer/session_page.py`:

```python
import asyncio
```

```python
    build_rehearsal_service,
```

Add this import:

```python
from char_lab_session_viewer.runtime import SessionViewerRuntime
```

In `_render_runtime_commands`, add a runtime lookup after `settings`:

```python
    runtime = state.active_runtime(session_state, namespace, settings)
```

Replace the full rehearsal call with:

```python
            updated = runtime.run(
                run_full_rehearsal(
                    session,
                    settings,
                    rehearsal_service=runtime.rehearsal_service,
                    take_manager=runtime.take_manager,
                )
            )
```

Replace the take generation call with:

```python
            updated = runtime.run(
                run_take(
                    session,
                    settings,
                    director_instruction=str(
                        session_state.get(
                            state.namespace_key(
                                namespace,
                                state.DIRECTOR_INSTRUCTION_KEY,
                            ),
                            "",
                        )
                    ),
                    max_turns=int(
                        session_state.get(
                            state.namespace_key(namespace, state.MAX_TURNS_KEY),
                            session.default_max_turns or 1,
                        )
                    ),
                    rehearsal_service=runtime.rehearsal_service,
                    take_manager=runtime.take_manager,
                )
            )
```

In `_render_stage_buttons`, add a runtime lookup after `settings` and replace the service construction:

```python
    runtime = state.active_runtime(session_state, namespace, settings)
    actor = actor_by_id(session, actor_id)
    partial = state.actor_partial(session_state, namespace, actor_id)
    service = runtime.rehearsal_service
```

Update each `_run_stage(...)` call to pass `runtime` after `actor_id`:

```python
            _run_stage(
                namespace,
                actor_id,
                runtime,
                generate_pre_read_query(service, session, actor, partial),
                "Pre-read query generated.",
            )
```

```python
            _run_stage(
                namespace,
                actor_id,
                runtime,
                retrieve_rehearsal_fragments(
                    service,
                    actor,
                    partial,
                    top_k=session.rehearsal_top_k,
                ),
                "Fragments retrieved.",
            )
```

```python
            _run_stage(
                namespace,
                actor_id,
                runtime,
                generate_post_read_instruction(service, session, actor, partial),
                "Post-read instruction generated.",
            )
```

Replace `_run_stage` with this function:

```python
def _run_stage(
    namespace: str,
    actor_id: str,
    runtime: SessionViewerRuntime,
    awaitable: Any,
    message: str,
) -> None:
    session_state = _session_state()
    try:
        partial = runtime.run(awaitable)
    except Exception as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    partials = session_state[state.namespace_key(namespace, state.PARTIALS_KEY)]
    partials[actor_id] = partial
    state.set_status(session_state, namespace, message)
```

- [ ] **Step 4: Run page tests and confirm they pass**

Run:

```powershell
python -m pytest tests/session_viewer/test_session_page.py -q
```

Expected: all tests in `tests/session_viewer/test_session_page.py` pass.

- [ ] **Step 5: Run focused session viewer tests**

Run:

```powershell
python -m pytest tests/session_viewer -q
```

Expected: all tests under `tests/session_viewer` pass.

- [ ] **Step 6: Commit session page runtime wiring**

Run:

```powershell
git add char_lab_session_viewer/session_page.py tests/session_viewer/test_session_page.py
git commit -m "feat: run session viewer commands on runtime loop"
```

Expected: commit succeeds with only those two paths staged.

---

### Task 5: Final Verification

**Files:**
- Review only: `char_lab/llm/client.py`
- Review only: `char_lab_session_viewer/runtime.py`
- Review only: `char_lab_session_viewer/state.py`
- Review only: `char_lab_session_viewer/session_page.py`
- Review only: `tests/llm/test_client.py`
- Review only: `tests/session_viewer/test_runtime.py`
- Review only: `tests/session_viewer/test_viewer_state.py`
- Review only: `tests/session_viewer/test_session_page.py`

- [ ] **Step 1: Format the codebase**

Run:

```powershell
ruff format .
```

Expected: ruff reports formatted files or leaves the tree unchanged.

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
python -m pytest -q
```

Expected: full suite passes.

- [ ] **Step 3: Run lint**

Run:

```powershell
ruff check .
```

Expected: no lint errors.

- [ ] **Step 4: Run type checking**

Run:

```powershell
pyright
```

Expected: `0 errors`.

- [ ] **Step 5: Verify no direct Streamlit page event-loop creation remains**

Run:

```powershell
rg -n "asyncio\\.run|build_rehearsal_service" char_lab_session_viewer/session_page.py
```

Expected: no matches.

- [ ] **Step 6: Verify runtime objects are not serialized into session JSON**

Run:

```powershell
rg -n "RUNTIME_KEY|runtime" char_lab_session_viewer/session_io.py char_lab_session_viewer/session_editor.py char_lab/models.py
```

Expected: no matches in these durable session and model files.

- [ ] **Step 7: Commit final formatting changes if formatter changed tracked files**

Run:

```powershell
git status --short
```

Expected: either no formatter changes or only files touched by this plan show as modified. If formatter changed files touched by this plan, run:

```powershell
git add char_lab/llm/client.py char_lab_session_viewer/runtime.py char_lab_session_viewer/state.py char_lab_session_viewer/session_page.py tests/llm/test_client.py tests/session_viewer/test_runtime.py tests/session_viewer/test_viewer_state.py tests/session_viewer/test_session_page.py
git commit -m "style: format session viewer runtime changes"
```

Expected: no unrelated files are staged.

---

## Self-Review Notes

- Spec coverage: Task 1 adds the client-owned async cleanup hook. Task 2 creates the runtime-only event loop owner and reusable services. Task 3 stores the runtime in namespaced `st.session_state` and replaces it on provider connection signature changes. Task 4 routes staged rehearsal, full rehearsal, and take generation through the runtime. Task 5 verifies no durable session model or JSON layer stores runtime objects.
- Placeholder scan: The plan contains concrete paths, commands, tests, function signatures, and implementation snippets. It avoids open-ended steps.
- Type consistency: `AsyncLoopRunner.run`, `SessionViewerRuntime.run`, and `_run_stage` all accept `Awaitable`-style command objects and return the awaited result through the same runtime runner. `settings_signature` is defined by `session_viewer_runtime_signature(settings)` and reused consistently in runtime construction and state replacement.
