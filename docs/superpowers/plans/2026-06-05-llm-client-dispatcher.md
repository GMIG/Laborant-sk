# LLM Client Dispatcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Centralize LangChain chat model construction in `char_lab/llm/client.py` and reuse OpenRouter HTTP client resources across calls with different generation settings.

**Architecture:** `client.py` becomes the provider dispatcher and owns OpenRouter connection-resource caching. Services keep prompt assembly and parsing logic, but stop importing provider-specific chat model classes. OpenRouter caches reusable HTTPX clients by provider/base URL/API key identity plus event-loop scope for async clients; generation fields remain per-call kwargs.

**Tech Stack:** Python, Pydantic, LangChain `ChatOpenAI`/`ChatOllama`, HTTPX, pytest, ruff, pyright.

---

## Pre-Flight

The worktree currently has an unrelated deleted file, `old-maxi-rbents.MD`. Do not stage, restore, or modify that file while executing this plan.

Run:

```powershell
git status --short
```

Expected relevant output before starting:

```text
 D old-maxi-rbents.MD
```

If Git reports an existing `.git/packed-refs.lock`, inspect running Git processes before attempting any Git operation. Do not remove a lock file while a Git process is active.

## File Structure

- Modify `requirements.txt`
  - Add direct `httpx` dependency because `client.py` will import HTTPX explicitly.

- Modify `char_lab/llm/client.py`
  - Keep provider-specific kwargs builders.
  - Add `build_chat_model`.
  - Keep `build_actor_chat_model` as a wrapper around `build_chat_model`.
  - Add OpenRouter HTTP client cache keyed by connection identity and async event-loop scope.

- Modify `char_lab/services/rehearsal.py`
  - Replace direct `ChatOpenAI` construction with `build_chat_model`.
  - Preserve existing rehearsal prompt and parsing behavior.

- Modify `char_lab/services/producer.py`
  - Replace direct `ChatOpenAI` construction with `build_chat_model`.
  - Preserve ProducerAgent tool behavior.

- Modify `tests/llm/test_client.py`
  - Add dispatcher and cache tests.
  - Keep existing kwargs mapping tests.

- Modify `tests/services/test_rehearsal.py`
  - Add one focused service test proving pre-read calls the dispatcher.
  - Existing ChatOpenAI monkeypatch tests can stay because `build_chat_model` still imports `ChatOpenAI`.

- Modify `tests/services/test_producer.py`
  - Add one focused service test proving ProducerAgent builds its agent app through the dispatcher.

---

### Task 1: Add Dispatcher And Cache Tests

**Files:**
- Modify: `tests/llm/test_client.py`
- Test: `tests/llm/test_client.py`

- [ ] **Step 1: Add imports for async and module-level cache testing**

At the top of `tests/llm/test_client.py`, change the imports to include `asyncio` and the generic dispatcher:

```python
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import SecretStr

from char_lab.config import Settings
from char_lab.llm import client as client_module
from char_lab.llm.client import (
    build_actor_chat_model,
    build_chat_model,
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
)
from char_lab.models import LLMSettings
```

- [ ] **Step 2: Add a cache reset helper**

Add this helper after `_settings`:

```python
def _clear_client_cache() -> None:
    with client_module._OPENROUTER_CONNECTIONS_LOCK:
        client_module._OPENROUTER_CONNECTIONS.clear()
```

- [ ] **Step 3: Add OpenRouter dispatcher default test**

Add this test after `test_build_chat_openai_kwargs_includes_reasoning_only_when_configured`:

```python
def test_build_chat_model_defaults_to_openrouter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", lambda: object())

    chat = build_chat_model(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(model="model-a"),
    )

    assert isinstance(chat, FakeChatOpenAI)
    assert captured["kwargs"]["model"] == "model-a"
    assert captured["kwargs"]["base_url"] == "https://example.invalid/v1"
    assert "http_client" in captured["kwargs"]
```

- [ ] **Step 4: Add OpenRouter reuse test for generation changes**

Add this test after the default dispatcher test:

```python
def test_build_chat_model_reuses_openrouter_clients_for_generation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def scenario() -> None:
        settings = _settings(tmp_path, api_key="test-key")
        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(
                model="model-a",
                temperature=0.1,
                max_tokens=111,
            ),
        )
        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(
                model="model-b",
                temperature=0.7,
                max_tokens=222,
                reasoning={"effort": "low"},
            ),
        )

    asyncio.run(scenario())

    assert len(sync_clients) == 1
    assert len(async_clients) == 1
    assert captured[0]["http_client"] is sync_clients[0]
    assert captured[1]["http_client"] is sync_clients[0]
    assert captured[0]["http_async_client"] is async_clients[0]
    assert captured[1]["http_async_client"] is async_clients[0]
    assert captured[0]["model"] == "model-a"
    assert captured[1]["model"] == "model-b"
    assert captured[0]["temperature"] == 0.1
    assert captured[1]["temperature"] == 0.7
    assert captured[0]["max_completion_tokens"] == 111
    assert captured[1]["max_completion_tokens"] == 222
    assert "reasoning" not in captured[0]
    assert captured[1]["reasoning"] == {"effort": "low"}
```

- [ ] **Step 5: Add OpenRouter separate-identity cache test**

Add this test after the generation changes test:

```python
def test_build_chat_model_separates_openrouter_clients_by_connection_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def scenario() -> None:
        settings_a = _settings(tmp_path, api_key="test-key-a")
        settings_b = Settings(
            project_root=tmp_path,
            openrouter_api_key="test-key-b",
            openrouter_base_url="https://example.invalid/v1",
            ollama_base_url="http://ollama.example:11434",
        )
        settings_c = Settings(
            project_root=tmp_path,
            openrouter_api_key="test-key-a",
            openrouter_base_url="https://other.example.invalid/v1",
            ollama_base_url="http://ollama.example:11434",
        )
        for settings in [settings_a, settings_b, settings_c]:
            build_chat_model(
                settings=settings,
                llm_settings=LLMSettings(model="model-a"),
            )

    asyncio.run(scenario())

    assert len(sync_clients) == 3
    assert len(async_clients) == 3
    assert [entry["http_client"] for entry in captured] == sync_clients
    assert [entry["http_async_client"] for entry in captured] == async_clients
```

- [ ] **Step 6: Add loop-scope cache test**

Add this test after the separate-identity test:

```python
def test_build_chat_model_uses_separate_async_clients_for_separate_event_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def build_once() -> None:
        build_chat_model(
            settings=_settings(tmp_path, api_key="test-key"),
            llm_settings=LLMSettings(model="model-a"),
        )

    asyncio.run(build_once())
    asyncio.run(build_once())

    assert len(sync_clients) == 1
    assert len(async_clients) == 2
    assert captured[0]["http_client"] is sync_clients[0]
    assert captured[1]["http_client"] is sync_clients[0]
    assert captured[0]["http_async_client"] is async_clients[0]
    assert captured[1]["http_async_client"] is async_clients[1]
```

- [ ] **Step 7: Add wrapper delegation test**

Add this test before `test_build_actor_chat_model_defaults_to_openrouter`:

```python
def test_build_actor_chat_model_delegates_to_generic_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    sentinel_chat = object()

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> object:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return sentinel_chat

    monkeypatch.setattr(client_module, "build_chat_model", fake_build_chat_model)
    settings = _settings(tmp_path, api_key="test-key")
    llm_settings = LLMSettings(model="model-a")

    chat = build_actor_chat_model(settings=settings, llm_settings=llm_settings)

    assert chat is sentinel_chat
    assert captured == {"settings": settings, "llm_settings": llm_settings}
```

- [ ] **Step 8: Add generic Ollama dispatch test**

Add this test after `test_build_actor_chat_model_uses_ollama_provider`:

```python
def test_build_chat_model_uses_ollama_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    fake_module = types.ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    setattr(fake_module, "ChatOllama", FakeChatOllama)
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)

    chat = build_chat_model(
        settings=_settings(tmp_path, api_key=None),
        llm_settings=LLMSettings(
            provider="ollama",
            model="llama3.1",
            temperature=0.1,
            max_tokens=123,
        ),
    )

    assert isinstance(chat, FakeChatOllama)
    assert captured["kwargs"] == {
        "model": "llama3.1",
        "base_url": "http://ollama.example:11434",
        "temperature": 0.1,
        "num_predict": 123,
    }
```

- [ ] **Step 9: Update unknown-provider test to cover generic dispatcher**

Replace `test_build_actor_chat_model_rejects_unknown_provider` with:

```python
def test_build_chat_model_rejects_unknown_provider(tmp_path: Path) -> None:
    llm_settings = LLMSettings.model_construct(
        provider=cast(Any, "unknown"),
        model="model-a",
    )

    with pytest.raises(RuntimeError, match="unsupported LLM provider: unknown"):
        build_chat_model(
            settings=_settings(tmp_path, api_key=None),
            llm_settings=llm_settings,
        )
```

- [ ] **Step 10: Run client tests and verify failure**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\llm\test_client.py -q
```

Expected: FAIL because `build_chat_model`, `_OPENROUTER_CONNECTIONS`, and HTTP client builder helpers do not exist yet.

- [ ] **Step 11: Commit failing tests**

Run:

```powershell
git add -- tests\llm\test_client.py
git commit -m "test: specify LLM dispatcher caching"
```

Expected: Commit succeeds and `git status --short` still shows only unrelated unstaged changes.

---

### Task 2: Implement Generic Dispatcher And OpenRouter Cache

**Files:**
- Modify: `requirements.txt`
- Modify: `char_lab/llm/client.py`
- Test: `tests/llm/test_client.py`

- [ ] **Step 1: Add direct HTTPX dependency**

In `requirements.txt`, add `httpx` after `langchain-chroma`:

```text
python-dotenv
pydantic>=2
langchain
langchain-community
langchain-openai
langchain-ollama
langchain-chroma
httpx
chromadb
langchain-text-splitters
streamlit
streamlit-code-editor
pytest
ruff
pyright
```

- [ ] **Step 2: Replace `client.py` with dispatcher implementation**

Replace the full contents of `char_lab/llm/client.py` with:

```python
from __future__ import annotations

import asyncio
import hashlib
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from char_lab.config import Settings
from char_lab.models import LLMSettings


def _effective_provider(llm_settings: LLMSettings) -> str:
    return llm_settings.provider or "openrouter"


@dataclass(frozen=True)
class _OpenRouterConnectionKey:
    provider: str
    base_url: str
    api_key_fingerprint: str


@dataclass
class _LoopScopedAsyncClient:
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]
    client: Any


@dataclass
class _OpenRouterConnectionResources:
    http_client: Any
    http_async_clients: dict[int, _LoopScopedAsyncClient] = field(
        default_factory=dict
    )


_OPENROUTER_CONNECTIONS_LOCK = threading.Lock()
_OPENROUTER_CONNECTIONS: dict[
    _OpenRouterConnectionKey,
    _OpenRouterConnectionResources,
] = {}


def _api_key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _openrouter_connection_key(settings: Settings) -> _OpenRouterConnectionKey:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    return _OpenRouterConnectionKey(
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        api_key_fingerprint=_api_key_fingerprint(settings.openrouter_api_key),
    )


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _build_sync_http_client() -> Any:
    import httpx

    return httpx.Client()


def _build_async_http_client() -> Any:
    import httpx

    return httpx.AsyncClient()


def _cached_openrouter_http_clients(settings: Settings) -> dict[str, Any]:
    key = _openrouter_connection_key(settings)
    loop = _running_loop()
    with _OPENROUTER_CONNECTIONS_LOCK:
        resources = _OPENROUTER_CONNECTIONS.get(key)
        if resources is None:
            resources = _OpenRouterConnectionResources(
                http_client=_build_sync_http_client()
            )
            _OPENROUTER_CONNECTIONS[key] = resources

        clients: dict[str, Any] = {"http_client": resources.http_client}
        if loop is None:
            return clients

        loop_id = id(loop)
        scoped_client = resources.http_async_clients.get(loop_id)
        if scoped_client is None or scoped_client.loop_ref() is not loop:
            scoped_client = _LoopScopedAsyncClient(
                loop_ref=weakref.ref(loop),
                client=_build_async_http_client(),
            )
            resources.http_async_clients[loop_id] = scoped_client
        clients["http_async_client"] = scoped_client.client
        return clients


def build_chat_openai_kwargs(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "api_key": SecretStr(settings.openrouter_api_key),
        "base_url": settings.openrouter_base_url,
        "temperature": llm_settings.temperature,
        "max_completion_tokens": llm_settings.max_tokens,
    }
    if llm_settings.reasoning is not None:
        kwargs["reasoning"] = llm_settings.reasoning
    return kwargs


def build_chat_ollama_kwargs(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "base_url": settings.ollama_base_url,
    }
    if llm_settings.temperature is not None:
        kwargs["temperature"] = llm_settings.temperature
    if llm_settings.max_tokens is not None:
        kwargs["num_predict"] = llm_settings.max_tokens
    return kwargs


def build_chat_model(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> Any:
    provider = _effective_provider(llm_settings)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        kwargs = build_chat_openai_kwargs(
            settings=settings,
            llm_settings=llm_settings,
        )
        kwargs.update(_cached_openrouter_http_clients(settings))
        return ChatOpenAI(**kwargs)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            **build_chat_ollama_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )

    raise RuntimeError(f"unsupported LLM provider: {provider}")


def build_actor_chat_model(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> Any:
    return build_chat_model(settings=settings, llm_settings=llm_settings)
```

- [ ] **Step 3: Run client tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\llm\test_client.py -q
```

Expected: PASS.

- [ ] **Step 4: Run formatting for touched files**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff format char_lab\llm\client.py tests\llm\test_client.py
```

Expected: Ruff reports Python files left unchanged or reformatted successfully.

- [ ] **Step 5: Run lint for touched files**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff check char_lab\llm\client.py tests\llm\test_client.py
```

Expected: PASS.

- [ ] **Step 6: Commit dispatcher implementation**

Run:

```powershell
git add -- requirements.txt char_lab\llm\client.py tests\llm\test_client.py
git commit -m "feat: centralize chat model dispatcher"
```

Expected: Commit succeeds and `git status --short` still shows only unrelated unstaged changes.

---

### Task 3: Migrate RehearsalService To Dispatcher

**Files:**
- Modify: `char_lab/services/rehearsal.py`
- Modify: `tests/services/test_rehearsal.py`
- Test: `tests/services/test_rehearsal.py`

- [ ] **Step 1: Update rehearsal import**

In `char_lab/services/rehearsal.py`, replace:

```python
from char_lab.llm.client import build_chat_openai_kwargs
```

with:

```python
from char_lab.llm.client import build_chat_model
```

- [ ] **Step 2: Replace pre-read direct ChatOpenAI construction**

In `generate_pre_read_query`, replace:

```python
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=effective_llm,
            )
        )
```

with:

```python
        chat = build_chat_model(
            settings=self.settings,
            llm_settings=effective_llm,
        )
```

Keep the existing `RuntimeError("rehearsal pre-read query model unavailable")` and prompt path validation above this block.

- [ ] **Step 3: Replace post-read direct ChatOpenAI construction**

In `generate_post_read_instruction`, replace:

```python
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=effective_llm,
            )
        )
```

with:

```python
        chat = build_chat_model(
            settings=self.settings,
            llm_settings=effective_llm,
        )
```

Keep the existing `RuntimeError("rehearsal post-read model unavailable")` and prompt path validation above this block.

- [ ] **Step 4: Add focused pre-read dispatcher test**

In `tests/services/test_rehearsal.py`, add this test after `test_pre_read_llm_uses_configured_query_count`:

```python
def test_pre_read_query_builds_chat_model_through_dispatcher(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}
    raw_response = json.dumps(
        {
            "queries": [
                {
                    "selected_category": "relationships",
                    "why_this_category": "first",
                    "query": "Anna relationships attachment conflict",
                }
            ]
        }
    )

    class FakeChat:
        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config

            class Response:
                content = raw_response

            return Response()

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> FakeChat:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr(
        "char_lab.services.rehearsal.build_chat_model",
        fake_build_chat_model,
    )
    prompt_path = tmp_path / "pre_read.md"
    prompt_path.write_text("SYSTEM PROMPT", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_pre_read=LLMSettings(
            model="query-model",
            temperature=0,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
        rehearsal_pre_read_query_count=1,
    )
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=settings,
        query_prompt_path=prompt_path,
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Performer Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    query_plan = _run(service.generate_pre_read_query(actor, _scene()))

    assert query_plan.items[0].query == "Anna relationships attachment conflict"
    assert captured["settings"] is settings
    assert captured["llm_settings"] == LLMSettings(
        model="query-model",
        temperature=0,
        max_tokens=800,
        prompt_path=prompt_path,
    )
```

- [ ] **Step 5: Verify no direct ChatOpenAI import remains in rehearsal service**

Run:

```powershell
rg -n "ChatOpenAI|build_chat_openai_kwargs" char_lab\services\rehearsal.py
```

Expected: no output.

- [ ] **Step 6: Run rehearsal tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\services\test_rehearsal.py -q
```

Expected: PASS.

- [ ] **Step 7: Run formatting and lint**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff format char_lab\services\rehearsal.py tests\services\test_rehearsal.py
.\.venv\Scripts\python.exe -m ruff check char_lab\services\rehearsal.py tests\services\test_rehearsal.py
```

Expected: both commands PASS.

- [ ] **Step 8: Commit rehearsal migration**

Run:

```powershell
git add -- char_lab\services\rehearsal.py tests\services\test_rehearsal.py
git commit -m "refactor: route rehearsal LLM construction through dispatcher"
```

Expected: Commit succeeds and `git status --short` still shows only unrelated unstaged changes.

---

### Task 4: Migrate ProducerAgent To Dispatcher

**Files:**
- Modify: `char_lab/services/producer.py`
- Modify: `tests/services/test_producer.py`
- Test: `tests/services/test_producer.py`

- [ ] **Step 1: Update producer import**

In `char_lab/services/producer.py`, replace:

```python
from char_lab.llm.client import build_chat_openai_kwargs
```

with:

```python
from char_lab.llm.client import build_chat_model
```

- [ ] **Step 2: Replace ProducerAgent direct ChatOpenAI construction**

In `_build_agent_app`, replace:

```python
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=settings,
            )
        )
```

with:

```python
        chat = build_chat_model(
            settings=self.settings,
            llm_settings=settings,
        )
```

Keep the existing producer model and prompt path validation above this block.

- [ ] **Step 3: Add focused producer dispatcher test**

In `tests/services/test_producer.py`, add this test after `test_producer_agent_sends_active_session_state_to_model`:

```python
def test_producer_agent_builds_agent_app_through_dispatcher(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}
    fake_chat = object()

    class FakeBuiltAgentApp:
        async def ainvoke(
            self,
            input_payload: dict[str, object],
            config: object | None = None,
        ) -> dict[str, list[AIMessage]]:
            captured["input_payload"] = input_payload
            captured["config"] = config
            return {"messages": [AIMessage(content="No action.")]}

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> object:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return fake_chat

    def fake_create_agent(
        *,
        model: object,
        tools: list[object],
        system_prompt: str,
    ) -> FakeBuiltAgentApp:
        captured["model"] = model
        captured["tools"] = tools
        captured["system_prompt"] = system_prompt
        return FakeBuiltAgentApp()

    monkeypatch.setattr(
        "char_lab.services.producer.build_chat_model",
        fake_build_chat_model,
    )
    monkeypatch.setattr("char_lab.services.producer.create_agent", fake_create_agent)
    settings = _settings(tmp_path)
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=settings,
    )

    result = _run(agent.ainvoke("what can we do next?"))

    assert result.message == "No action."
    assert captured["settings"] is settings
    assert captured["llm_settings"] == LLMSettings(
        model="producer-model",
        temperature=0,
        max_tokens=200,
        prompt_path=settings.producer_agent.prompt_path,
    )
    assert captured["model"] is fake_chat
    assert captured["system_prompt"] == "PRODUCER SYSTEM PROMPT"
    assert len(captured["tools"]) == 3
```

- [ ] **Step 4: Verify no direct ChatOpenAI import remains in producer service**

Run:

```powershell
rg -n "ChatOpenAI|build_chat_openai_kwargs" char_lab\services\producer.py
```

Expected: no output.

- [ ] **Step 5: Run producer tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\services\test_producer.py -q
```

Expected: PASS.

- [ ] **Step 6: Run formatting and lint**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff format char_lab\services\producer.py tests\services\test_producer.py
.\.venv\Scripts\python.exe -m ruff check char_lab\services\producer.py tests\services\test_producer.py
```

Expected: both commands PASS.

- [ ] **Step 7: Commit producer migration**

Run:

```powershell
git add -- char_lab\services\producer.py tests\services\test_producer.py
git commit -m "refactor: route producer LLM construction through dispatcher"
```

Expected: Commit succeeds and `git status --short` still shows only unrelated unstaged changes.

---

### Task 5: Final Integration Verification

**Files:**
- Inspect: `char_lab/`
- Inspect: `tests/`

- [ ] **Step 1: Verify no service constructs ChatOpenAI directly**

Run:

```powershell
rg -n "from langchain_openai import ChatOpenAI|ChatOpenAI\(" char_lab\services
```

Expected: no output.

- [ ] **Step 2: Verify all direct chat model construction helpers live in client.py**

Run:

```powershell
rg -n "ChatOpenAI|ChatOllama|build_chat_model|build_actor_chat_model|build_chat_openai_kwargs" char_lab
```

Expected:

```text
char_lab\llm\client.py contains ChatOpenAI, ChatOllama, build_chat_model, build_actor_chat_model, build_chat_openai_kwargs
char_lab\services\actor.py imports build_actor_chat_model
char_lab\services\rehearsal.py imports build_chat_model
char_lab\services\producer.py imports build_chat_model
```

- [ ] **Step 3: Run focused test suite**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\llm\test_client.py tests\services\test_actor.py tests\services\test_rehearsal.py tests\services\test_producer.py -q
```

Expected: PASS.

- [ ] **Step 4: Run normal project verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff format .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\pyright
```

Expected: all commands PASS. If a command fails, fix the implementation before changing tests.

- [ ] **Step 5: Review final diff**

Run:

```powershell
git diff --stat
git diff -- char_lab\llm\client.py char_lab\services\rehearsal.py char_lab\services\producer.py tests\llm\test_client.py tests\services\test_rehearsal.py tests\services\test_producer.py requirements.txt
```

Expected: Diff is limited to dispatcher implementation, service construction routing, tests, and the direct `httpx` dependency.

- [ ] **Step 6: Commit final verification fixes**

If final verification required any fixes after the Task 4 commit, run:

```powershell
git add -- requirements.txt char_lab\llm\client.py char_lab\services\rehearsal.py char_lab\services\producer.py tests\llm\test_client.py tests\services\test_rehearsal.py tests\services\test_producer.py
git commit -m "test: verify LLM dispatcher integration"
```

Expected: Commit succeeds when there are staged verification fixes. If there are no changes after Step 4, do not create an empty commit.

---

## Completion Criteria

- `char_lab/llm/client.py` is the only runtime module that imports `ChatOpenAI` or `ChatOllama`.
- `build_chat_model` is the general dispatcher.
- `build_actor_chat_model` delegates to `build_chat_model`.
- OpenRouter connection resources are lazy and reused across generation setting changes.
- OpenRouter async resources are not reused across different event-loop scopes.
- Rehearsal and ProducerAgent services no longer construct `ChatOpenAI` directly.
- Actor turn, rehearsal, producer, and client tests pass.
- Normal verification passes: `ruff format .`, `pytest -q`, `ruff check .`, and `pyright`.
