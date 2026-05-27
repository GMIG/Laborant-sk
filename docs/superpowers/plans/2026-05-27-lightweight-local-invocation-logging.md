# Lightweight Local Invocation Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add concise, locally controlled logs for StoryLab model invocations, ProducerAgent tools, and critical runtime operations without logging creative content or secrets.

**Architecture:** Add one focused `runtime_logging.py` module that owns a LangChain `AsyncCallbackHandler`, safe invocation metadata, sanitized configuration summaries, timing, and launch-time log-level setup. Attach the callback only to chat-model invocation paths; preserve `ProducerToolEvent` for executed tools and add explicit service-boundary logs for operations LangChain does not own. Use a single `--log-level` startup flag, defaulting to `WARNING`, for scripts and Streamlit.

**Tech Stack:** Python 3, standard `logging` and `argparse`, LangChain `AsyncCallbackHandler`, Pydantic settings, pytest, Ruff, Pyright, Streamlit.

---

## File Structure

| File | Responsibility In This Change |
| --- | --- |
| `storylab/rag_lab/runtime_logging.py` | New local callback, safe metadata builder, duration helper, log-level setup, sanitized `config.ready` output. |
| `storylab/rag_lab/config.py` | Ensure the reported active embedding model matches the backend actually selected without credentials. |
| `storylab/rag_lab/actor_service.py` | Attach model callback metadata for actor-turn generation. |
| `storylab/rag_lab/rehearsal.py` | Attach model callback metadata for pre/post read generation and emit retrieval operation summaries. |
| `storylab/rag_lab/producer_agent.py` | Attach callback metadata to agent model runs and replace raw tool argument logs with safe tool lifecycle logs. |
| `storylab/rag_lab/corpus_service.py` | Emit corpus ingestion lifecycle summaries. |
| `storylab/rag_lab/session_service.py` | Emit session load/save, rehearsal, and take summaries. |
| `scripts/ingest_corpus.py` | Accept `--log-level`, configure logs, and emit `config.ready`. |
| `scripts/run_experiment.py` | Accept `--log-level`, configure logs, and emit `config.ready`. |
| `scripts/run_session.py` | Accept `--log-level`, configure logs, and emit `config.ready`. |
| `scripts/run_producer_agent.py` | Change existing log-level behavior to the shared startup control and emit `config.ready`. |
| `char_lab_streamlit/app.py` | Parse Streamlit script arguments and configure runtime logging. |
| `char_lab_streamlit/state.py` | Emit one configuration summary when a session is started. |
| `tests/test_runtime_logging.py` | New callback, sanitization, configuration-summary, and timing-state tests. |
| Existing service/script/UI tests | Assert wiring, lifecycle log safety, and flag defaults without broad refactors. |
| `README.md` | Document enabling local logs from CLI and Streamlit. |

`storylab/rag_lab/run_logger.py`, session models, prompt files, corpus storage
schemas, and UI tool-event rendering remain unchanged.

### Task 1: Add Runtime Logging Primitives And Accurate Embedding Reporting

**Files:**
- Create: `storylab/rag_lab/runtime_logging.py`
- Create: `tests/test_runtime_logging.py`
- Modify: `storylab/rag_lab/config.py:262-267`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Write failing tests for the callback, safe configuration output, and actual embedding backend**

Create `tests/test_runtime_logging.py` with focused tests that call the callback
directly rather than requiring live model access:

```python
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import LLMSettings
from storylab.rag_lab.runtime_logging import (
    LocalInvocationCallback,
    invocation_config,
    log_config_ready,
)


def _run(coro):
    return asyncio.run(coro)


def test_callback_logs_safe_model_lifecycle_without_content(caplog) -> None:
    callback = LocalInvocationCallback()
    run_id = uuid4()
    metadata = {
        "phase": "actor_turn",
        "actor_id": "actor-anna",
        "provider": "ollama",
        "model": "llama3.1",
    }
    response = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="SECRET OUTPUT"))]],
        llm_output={"token_usage": {"total_tokens": 17}},
    )

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.runtime_logging"):
        _run(
            callback.on_chat_model_start(
                {},
                [[HumanMessage(content="SECRET PROMPT")]],
                run_id=run_id,
                metadata=metadata,
            )
        )
        _run(callback.on_llm_end(response, run_id=run_id))

    assert "llm.start phase=actor_turn actor_id=actor-anna provider=ollama model=llama3.1" in caplog.text
    assert "llm.end phase=actor_turn actor_id=actor-anna" in caplog.text
    assert "total_tokens=17" in caplog.text
    assert "SECRET PROMPT" not in caplog.text
    assert "SECRET OUTPUT" not in caplog.text


def test_callback_error_logs_type_not_exception_message(caplog) -> None:
    callback = LocalInvocationCallback()
    run_id = uuid4()

    with caplog.at_level(logging.WARNING, logger="storylab.rag_lab.runtime_logging"):
        _run(
            callback.on_chat_model_start(
                {},
                [[]],
                run_id=run_id,
                metadata={"phase": "rehearsal_pre_read", "actor_id": "actor-anna"},
            )
        )
        _run(callback.on_llm_error(RuntimeError("SECRET REQUEST"), run_id=run_id))

    assert "llm.error phase=rehearsal_pre_read actor_id=actor-anna" in caplog.text
    assert "error=RuntimeError" in caplog.text
    assert "SECRET REQUEST" not in caplog.text


def test_callback_keeps_concurrent_metadata_by_run_id(caplog) -> None:
    callback = LocalInvocationCallback()
    anna_run = uuid4()
    vronsky_run = uuid4()

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.runtime_logging"):
        _run(callback.on_chat_model_start({}, [[]], run_id=anna_run, metadata={"phase": "actor_turn", "actor_id": "anna"}))
        _run(callback.on_chat_model_start({}, [[]], run_id=vronsky_run, metadata={"phase": "actor_turn", "actor_id": "vronsky"}))
        _run(callback.on_llm_end(LLMResult(generations=[]), run_id=vronsky_run))
        _run(callback.on_llm_end(LLMResult(generations=[]), run_id=anna_run))

    lines = caplog.text.splitlines()
    assert any("llm.end phase=actor_turn actor_id=anna" in line for line in lines)
    assert any("llm.end phase=actor_turn actor_id=vronsky" in line for line in lines)


def test_invocation_config_exposes_only_explicit_safe_metadata() -> None:
    config = invocation_config(
        phase="rehearsal_post_read",
        actor_id="actor-anna",
        corpus_id="corpus-a",
        provider="openrouter",
        model="model-a",
    )

    assert config["metadata"] == {
        "phase": "rehearsal_post_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "model-a",
    }
    assert len(config["callbacks"]) == 1
    assert isinstance(config["callbacks"][0], LocalInvocationCallback)


def test_log_config_ready_does_not_expose_key_value(caplog, tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        runs_dir=tmp_path / "runs",
        openrouter_api_key="SECRET-KEY",
        embedding_model="remote-embedding",
        actor_turn=LLMSettings(provider="ollama", model="llama3.1"),
        producer_agent=LLMSettings(model="producer-model"),
    )

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.runtime_logging"):
        log_config_ready(settings)

    assert "config.ready" in caplog.text
    assert "actor_provider=ollama" in caplog.text
    assert "embedding_model=remote-embedding" in caplog.text
    assert "openrouter_key_present=True" in caplog.text
    assert "SECRET-KEY" not in caplog.text
```

Append the settings correctness test to `tests/test_config.py`:

```python
def test_active_embedding_model_uses_fallback_without_remote_credentials(
    tmp_path: Path,
) -> None:
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key=None,
        embedding_model="remote-embedding",
        fallback_embedding_model="deterministic-hash-v1",
    )

    assert settings.active_embedding_model == "deterministic-hash-v1"
```

- [ ] **Step 2: Run the tests to verify that the new module and corrected backend behavior are absent**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_runtime_logging.py tests/test_config.py -q
```

Expected: collection fails because `storylab.rag_lab.runtime_logging` does not
exist, and after that module is introduced the new embedding-backend assertion
fails until `active_embedding_model` is corrected.

- [ ] **Step 3: Implement the local callback and logging helpers**

Create `storylab/rag_lab/runtime_logging.py`:

```python
from __future__ import annotations

import argparse
import logging
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from storylab.rag_lab.config import Settings


logger = logging.getLogger(__name__)
DEFAULT_LOG_LEVEL = "WARNING"
LOG_LEVEL_CHOICES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_SAFE_METADATA_KEYS = (
    "phase",
    "actor_id",
    "corpus_id",
    "session_id",
    "provider",
    "model",
)


def duration_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVEL_CHOICES,
        default=DEFAULT_LOG_LEVEL,
        help="Console logging level; INFO enables concise runtime lifecycle logs.",
    )


def configure_runtime_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper())
    logging.basicConfig(level=level, format="%(levelname)s:%(message)s")
    logging.getLogger("storylab").setLevel(level)
    logging.getLogger("char_lab_streamlit").setLevel(level)


def _safe_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    values = metadata or {}
    return {
        key: str(values[key])
        for key in _SAFE_METADATA_KEYS
        if values.get(key) is not None
    }


def _format_fields(fields: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in fields.items())


def _usage_fields(response: LLMResult) -> dict[str, int]:
    output = response.llm_output or {}
    raw_usage = output.get("token_usage")
    if not isinstance(raw_usage, dict):
        return {}
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance((value := raw_usage.get(key)), int)
    }


def invocation_config(
    *,
    phase: str,
    provider: str,
    model: str,
    actor_id: str | None = None,
    corpus_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    metadata = _safe_metadata(
        {
            "phase": phase,
            "actor_id": actor_id,
            "corpus_id": corpus_id,
            "session_id": session_id,
            "provider": provider,
            "model": model,
        }
    )
    return {
        "callbacks": [LocalInvocationCallback()],
        "metadata": metadata,
    }


def log_config_ready(settings: Settings) -> None:
    logger.info(
        "config.ready pre_read_provider=openrouter pre_read_model=%s "
        "post_read_provider=openrouter post_read_model=%s "
        "actor_provider=%s actor_model=%s "
        "producer_provider=openrouter producer_model=%s "
        "embedding_model=%s runs_dir=%s openrouter_key_present=%s "
        "actor_rehearsals=%s retrievals=%s ingestions=%s",
        settings.rehearsal_pre_read.model or "none",
        settings.rehearsal_post_read.model or "none",
        settings.actor_turn.provider or "openrouter",
        settings.actor_turn.model or "none",
        settings.producer_agent.model or "none",
        settings.active_embedding_model,
        settings.runs_dir,
        settings.openrouter_api_key is not None,
        settings.max_concurrent_actor_rehearsals,
        settings.max_concurrent_retrievals,
        settings.max_concurrent_ingestions,
    )


class LocalInvocationCallback(AsyncCallbackHandler):
    def __init__(self) -> None:
        self._active_runs: dict[UUID, tuple[float, dict[str, str]]] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, kwargs
        fields = _safe_metadata(metadata)
        self._active_runs[run_id] = (perf_counter(), fields)
        try:
            logger.info("llm.start %s", _format_fields(fields))
        except Exception:
            return

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            **_usage_fields(response),
        }
        try:
            logger.info("llm.end %s", _format_fields(output_fields))
        except Exception:
            return

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            "error": type(error).__name__,
        }
        try:
            logger.warning("llm.error %s", _format_fields(output_fields))
        except Exception:
            return
```

Use the actual backend in `storylab/rag_lab/config.py`:

```python
    @property
    def active_embedding_model(self) -> str:
        if self.has_remote_embedding_model:
            return self.embedding_model or self.fallback_embedding_model
        return self.fallback_embedding_model
```

This is required for truthful `config.ready` and corpus metadata: the
embedding builder already falls back locally when an API key is absent.

- [ ] **Step 4: Run focused tests and type/lint checks for the new module**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_runtime_logging.py tests/test_config.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/runtime_logging.py storylab/rag_lab/config.py tests/test_runtime_logging.py tests/test_config.py
.\.venv\Scripts\pyright.exe storylab/rag_lab/runtime_logging.py storylab/rag_lab/config.py tests/test_runtime_logging.py tests/test_config.py
```

Expected: all tests pass and both static checks report no errors.
`messages` is typed as `list[list[BaseMessage]]`, matching the installed
callback signature, and is deliberately not inspected for logging.

- [ ] **Step 5: Commit the logging primitives**

```powershell
git add storylab/rag_lab/runtime_logging.py storylab/rag_lab/config.py tests/test_runtime_logging.py tests/test_config.py
git commit -m "Add local invocation logging primitives"
```

### Task 2: Attach Chat-Model Callbacks And Retrieval Summaries

**Files:**
- Modify: `storylab/rag_lab/actor_service.py`
- Modify: `storylab/rag_lab/rehearsal.py`
- Modify: `tests/test_actor_service.py`
- Modify: `tests/test_rehearsal.py`

- [ ] **Step 1: Update model fakes and write failing assertions for callback metadata**

In every fake chat model in `tests/test_actor_service.py` and
`tests/test_rehearsal.py`, accept LangChain invocation configuration without
changing returned content:

```python
        async def ainvoke(
            self,
            messages: object,
            config: object | None = None,
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config
```

For stubs that do not currently use a `captured` dictionary, accept
`config: object | None = None` and ignore it.

Add these assertions to
`test_actor_service_uses_prompt_file_and_runtime_human_input`:

```python
    config = cast(dict[str, Any], captured["config"])
    assert config["metadata"] == {
        "phase": "actor_turn",
        "actor_id": "actor-anna",
        "provider": "openrouter",
        "model": "actor-model",
    }
```

Capture `config` in `test_pre_read_query_uses_configured_query_count`, then add:

```python
    config = cast(dict[str, Any], captured["config"])
    assert config["metadata"] == {
        "phase": "rehearsal_pre_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "query-model",
    }
```

Capture `config` in
`test_post_read_llm_uses_system_prompt_file_and_human_runtime_input`, then
add:

```python
    config = cast(dict[str, Any], captured["config"])
    assert config["metadata"] == {
        "phase": "rehearsal_post_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "post-model",
    }
```

Add a retrieval-log safety test to `tests/test_rehearsal.py`:

```python
def test_retrieval_logs_safe_summary_without_query_or_fragment_text(
    tmp_path, caplog
) -> None:
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path, retrieval_top_k=2),
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query = RehearsalQuery(
        query_id="query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query="SECRET SEARCH QUERY",
            )
        ],
        created_at="2026-05-27T00:00:00+00:00",
    )

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.rehearsal"):
        _run(service.retrieve_rehearsal_fragments(actor, query))

    assert "retrieval.end actor_id=actor-anna corpus_id=corpus-a" in caplog.text
    assert "selected_chunks=1" in caplog.text
    assert "SECRET SEARCH QUERY" not in caplog.text
    assert "Anna speaks with restraint" not in caplog.text


def test_retrieval_error_logs_type_without_query_content(tmp_path, caplog) -> None:
    class FailingCorpusService:
        async def retrieve(self, corpus_id, query, top_k=3, filters=None, *, limits=None):
            raise RuntimeError("SECRET RETRIEVAL DETAIL")

    service = RehearsalService(
        corpus_service=FailingCorpusService(),
        settings=_settings(tmp_path),
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query = RehearsalQuery(
        query_id="query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query="SECRET SEARCH QUERY",
            )
        ],
        created_at="2026-05-27T00:00:00+00:00",
    )

    with caplog.at_level(logging.WARNING, logger="storylab.rag_lab.rehearsal"):
        with pytest.raises(RuntimeError):
            _run(service.retrieve_rehearsal_fragments(actor, query))

    assert "retrieval.error actor_id=actor-anna corpus_id=corpus-a error=RuntimeError" in caplog.text
    assert "SECRET SEARCH QUERY" not in caplog.text
    assert "SECRET RETRIEVAL DETAIL" not in caplog.text
```

Add `import logging` at the top of `tests/test_rehearsal.py`.

- [ ] **Step 2: Run the affected tests and verify missing callback/log wiring fails**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_actor_service.py tests/test_rehearsal.py -q
```

Expected: assertions fail because invocation `config` is not yet passed and
`retrieval.end` is not logged.

- [ ] **Step 3: Pass callback configuration from actor generation**

In `storylab/rag_lab/actor_service.py`, import:

```python
from storylab.rag_lab.runtime_logging import invocation_config
```

Replace the invocation at the end of `generate_turn()`:

```python
        response = await chat.ainvoke(
            messages,
            config=invocation_config(
                phase="actor_turn",
                actor_id=actor.actor_id,
                provider=settings.provider or "openrouter",
                model=model,
            ),
        )
```

Do not add tools to actor turns and do not log formatted prompt input.

- [ ] **Step 4: Pass callback configuration from rehearsal generation and add retrieval logs**

In `storylab/rag_lab/rehearsal.py`, add imports:

```python
import logging
from time import perf_counter

from storylab.rag_lab.runtime_logging import duration_ms, invocation_config


logger = logging.getLogger(__name__)
```

Update the pre-read invocation:

```python
        response = await chat.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ],
            config=invocation_config(
                phase="rehearsal_pre_read",
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                provider="openrouter",
                model=effective_llm.model,
            ),
        )
```

Update the post-read invocation similarly:

```python
        response = await chat.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ],
            config=invocation_config(
                phase="rehearsal_post_read",
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                provider="openrouter",
                model=effective_llm.model,
            ),
        )
```

Replace the body of `retrieve_rehearsal_fragments()` after
`resolved_top_k` is computed with this logged form, keeping its selection
semantics unchanged:

```python
        started_at = perf_counter()
        selected: list[RetrievedChunk] = []
        selected_chunk_ids: set[tuple[str, str]] = set()
        try:
            candidate_lists = await asyncio.gather(
                *(
                    self.corpus_service.retrieve(
                        corpus_id=actor.source_corpus_id,
                        query=item.query,
                        top_k=resolved_top_k,
                        limits=active_limits,
                    )
                    for item in query_plan.items
                )
            )
            for candidates in candidate_lists:
                for chunk in candidates:
                    chunk_key = (chunk.corpus_id, chunk.chunk_id)
                    if chunk_key in selected_chunk_ids:
                        continue
                    selected.append(chunk)
                    selected_chunk_ids.add(chunk_key)
                    break
        except Exception as exc:
            logger.warning(
                "retrieval.error actor_id=%s corpus_id=%s error=%s duration_ms=%s",
                actor.actor_id,
                actor.source_corpus_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise

        logger.info(
            "retrieval.end actor_id=%s corpus_id=%s query_count=%s top_k=%s "
            "selected_chunks=%s duration_ms=%s",
            actor.actor_id,
            actor.source_corpus_id,
            len(query_plan.items),
            resolved_top_k,
            len(selected),
            duration_ms(started_at),
        )
        return selected
```

- [ ] **Step 5: Run direct model and rehearsal tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_actor_service.py tests/test_rehearsal.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/actor_service.py storylab/rag_lab/rehearsal.py tests/test_actor_service.py tests/test_rehearsal.py
.\.venv\Scripts\pyright.exe storylab/rag_lab/actor_service.py storylab/rag_lab/rehearsal.py tests/test_actor_service.py tests/test_rehearsal.py
```

Expected: all pass. The fake chat models accept but do not execute callbacks;
`tests/test_runtime_logging.py` already verifies callback behavior itself.

- [ ] **Step 6: Commit model and retrieval logging**

```powershell
git add storylab/rag_lab/actor_service.py storylab/rag_lab/rehearsal.py tests/test_actor_service.py tests/test_rehearsal.py
git commit -m "Trace chat model and retrieval operations locally"
```

### Task 3: Instrument ProducerAgent Model Decisions And Sanitize Tool Logs

**Files:**
- Modify: `storylab/rag_lab/producer_agent.py`
- Modify: `tests/test_producer_agent.py`

- [ ] **Step 1: Update fake agent apps and write failing safe-log and callback-config assertions**

Update `FakeAgentApp` in `tests/test_producer_agent.py`:

```python
class FakeAgentApp:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.seen_inputs: list[dict[str, Any]] = []
        self.seen_configs: list[dict[str, Any] | None] = []

    async def ainvoke(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.seen_inputs.append(payload)
        self.seen_configs.append(config)
        return self.response
```

Change each inline fake `agent_app.ainvoke(self, payload)` signature in this
test file to accept `config: dict[str, Any] | None = None`, without changing
its response behavior.

Add:

```python
def test_producer_agent_passes_safe_model_callback_metadata(tmp_path) -> None:
    app = FakeAgentApp({"messages": [AIMessage(content="No action.")]})
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    _run(agent.ainvoke("SECRET USER COMMAND"))

    assert app.seen_configs[0] is not None
    assert app.seen_configs[0]["metadata"] == {
        "phase": "producer_agent",
        "session_id": "session-room",
        "provider": "openrouter",
        "model": "producer-model",
    }
```

Replace the current raw tool-log expectation in
`test_producer_agent_logs_tool_invocation` with:

```python
    assert result.tool_name == "run_take"
    assert "tool.start name=run_take session_id=session-room" in caplog.text
    assert "tool.end name=run_take session_id=session-room outcome=completed" in caplog.text
    assert "quieter" not in caplog.text
```

Add a failing-tool safety assertion using an existing error scenario:

```python
def test_producer_agent_error_log_does_not_echo_tool_error_message(tmp_path, caplog):
    class ErrorSessionService(FakeSessionService):
        async def start_rehearsal(self, session: CoreSession) -> CoreSession:
            raise RuntimeError("SECRET PROVIDER DETAIL")

    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "start_rehearsal", "args": {}, "id": "call_1"}],
                )
            ]
        }
    )
    agent = ProducerAgent(
        session=_session(),
        session_service=ErrorSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    with caplog.at_level(logging.WARNING, logger="storylab.rag_lab.producer_agent"):
        _run(agent.ainvoke("start it"))

    assert "tool.end name=start_rehearsal session_id=session-room outcome=error error=RuntimeError" in caplog.text
    assert "SECRET PROVIDER DETAIL" not in caplog.text
```

- [ ] **Step 2: Run ProducerAgent tests and verify they fail before implementation**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_producer_agent.py -q
```

Expected: callback-config and new sanitized lifecycle-log assertions fail; any
unconverted fake app signatures identify remaining mechanical updates required
by the new LangChain `config` argument.

- [ ] **Step 3: Attach model callback metadata to the agent app invocation**

In `storylab/rag_lab/producer_agent.py`, import:

```python
from storylab.rag_lab.runtime_logging import invocation_config
```

Immediately before invoking `self.agent_app`, resolve the producer model
configuration and pass callback metadata:

```python
                producer_llm = self._resolve_llm_settings()
                output = await self.agent_app.ainvoke(
                    {"messages": messages},
                    config=invocation_config(
                        phase="producer_agent",
                        session_id=self.session.session_id,
                        provider="openrouter",
                        model=producer_llm.model or "none",
                    ),
                )
```

This config is inherited by the LangChain-created agent's nested model calls.
The callback does not implement tool callbacks; executed tool truth remains in
`ProducerToolEvent`.

- [ ] **Step 4: Replace raw argument logging with event-owned safe lifecycle logs**

Remove these existing lines from each tool body:

```python
logger.info("ProducerAgent invoking tool run_take with args: %s", args)
logger.info("ProducerAgent invoking tool save_session with args: %s", args)
logger.info(
    "ProducerAgent invoking tool start_rehearsal with args: %s",
    args,
)
```

Change the event emitters to log once per actual tool event:

```python
    def _emit_started_event(self, event: ProducerToolEvent) -> None:
        self._tool_events.append(event)
        logger.info(
            "tool.start name=%s session_id=%s",
            event.tool_name,
            self.session.session_id,
        )
        if self._event_sink is None:
            return
        try:
            self._event_sink.producer_tool_started_event(event)
        except Exception as exc:
            logger.warning(
                "ProducerAgent event sink start event error: %s",
                type(exc).__name__,
            )

    def _emit_ended_event(
        self,
        event: ProducerToolEvent,
        *,
        error_type: str | None = None,
    ) -> None:
        self._tool_events.append(event)
        log = logger.warning if event.phase == "error" else logger.info
        if error_type is None:
            log(
                "tool.end name=%s session_id=%s outcome=%s",
                event.tool_name,
                self.session.session_id,
                event.phase,
            )
        else:
            log(
                "tool.end name=%s session_id=%s outcome=%s error=%s",
                event.tool_name,
                self.session.session_id,
                event.phase,
                error_type,
            )
        if self._event_sink is None:
            return
        try:
            self._event_sink.producer_tool_ended_event(event)
        except Exception as exc:
            logger.warning(
                "ProducerAgent event sink end event error: %s",
                type(exc).__name__,
            )
```

For each `except Exception as exc` inside a tool body, pass the safe type while
retaining the existing event message for UI behavior:

```python
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="error",
                        tool_name="run_take",
                        message=str(exc),
                        args=args,
                    ),
                    error_type=type(exc).__name__,
                )
```

Apply that same `error_type` argument for `save_session` and
`start_rehearsal`.

Finally sanitize the existing non-tool warning paths:

```python
                logger.warning(
                    "ProducerAgent invocation error: %s",
                    type(exc).__name__,
                )
```

and in `_emit_actor_turn()`:

```python
            logger.warning(
                "ProducerAgent event sink actor turn error: %s",
                type(exc).__name__,
            )
```

- [ ] **Step 5: Verify ProducerAgent behavior and logs**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_producer_agent.py tests/test_run_producer_agent.py tests/test_char_lab_app.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/producer_agent.py tests/test_producer_agent.py
.\.venv\Scripts\pyright.exe storylab/rag_lab/producer_agent.py tests/test_producer_agent.py
```

Expected: tests pass; existing event sink and UI-result semantics remain
unchanged while logs no longer contain raw tool input or arbitrary exceptions.

- [ ] **Step 6: Commit ProducerAgent instrumentation**

```powershell
git add storylab/rag_lab/producer_agent.py tests/test_producer_agent.py
git commit -m "Log ProducerAgent invocations safely"
```

### Task 4: Add Corpus And Session Lifecycle Summaries

**Files:**
- Modify: `storylab/rag_lab/corpus_service.py`
- Modify: `storylab/rag_lab/session_service.py`
- Modify: `tests/test_corpus_service.py`
- Modify: `tests/test_session_service.py`

- [ ] **Step 1: Write failing tests for safe corpus and session workflow logs**

Add `import logging` to `tests/test_corpus_service.py`, then add:

```python
def test_ingest_logs_operation_summary_without_source_text(tmp_path, caplog):
    source = tmp_path / "source.txt"
    source.write_text("SECRET SOURCE SENTENCE.", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(settings=settings)

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.corpus_service"):
        _run(
            service.create_corpus(
                source,
                title="Tiny",
                corpus_id="tiny",
                chunk_size=100,
                chunk_overlap=0,
                clean_source=False,
            )
        )

    assert "corpus.ingest.start corpus_id=tiny" in caplog.text
    assert "embedding_model=deterministic-hash-v1" in caplog.text
    assert "corpus.ingest.end corpus_id=tiny" in caplog.text
    assert "SECRET SOURCE SENTENCE" not in caplog.text


def test_ingest_error_log_contains_type_not_error_message(tmp_path, caplog):
    settings = Settings(project_root=tmp_path, corpora_dir=tmp_path / "corpora")
    service = CorpusService(settings=settings)

    with caplog.at_level(logging.WARNING, logger="storylab.rag_lab.corpus_service"):
        with pytest.raises(ValueError):
            _run(
                service.create_corpus(
                    tmp_path / "SECRET-MISSING.txt",
                    title="Tiny",
                    corpus_id="tiny",
                )
            )

    assert "corpus.ingest.error corpus_id=tiny error=ValueError" in caplog.text
    assert "SECRET-MISSING" not in caplog.text
```

Add `import logging` to `tests/test_session_service.py`, then add:

```python
def test_session_load_and_save_log_safe_identifiers(tmp_path, caplog):
    service, _, _ = _service(tmp_path)
    path = _write_session_seed(tmp_path, _ready_session_payload())

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.session_service"):
        session = service.create_from_json_file(path, phase="ready")
        service.save_to_json_file(session, tmp_path / "saved.json")

    assert "session.load session_id=session-room status=ready" in caplog.text
    assert "session.save session_id=session-room status=ready" in caplog.text


def test_rehearsal_and_take_log_summaries_without_director_content(tmp_path, caplog):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path), phase="draft")

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.session_service"):
        ready = _run(service.start_rehearsal(session))
        _run(
            service.run_take(
                ready,
                director_instruction="SECRET DIRECTOR INSTRUCTION",
                max_turns=2,
            )
        )

    assert "rehearsal.start session_id=session-room" in caplog.text
    assert "rehearsal.end session_id=session-room" in caplog.text
    assert "take.start session_id=session-room scene_id=room max_turns=2" in caplog.text
    assert "take.end session_id=session-room" in caplog.text
    assert "SECRET DIRECTOR INSTRUCTION" not in caplog.text
```

- [ ] **Step 2: Run lifecycle tests and verify logs are absent**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_corpus_service.py tests/test_session_service.py -q
```

Expected: new `caplog` assertions fail because lifecycle logs are not yet
emitted.

- [ ] **Step 3: Log corpus ingestion lifecycle without logging corpus text or source paths**

In `storylab/rag_lab/corpus_service.py`, import:

```python
import logging
from time import perf_counter

from storylab.rag_lab.runtime_logging import duration_ms


logger = logging.getLogger(__name__)
```

At the start of `create_corpus()`, compute the safe id and log attempted work
before validation:

```python
        started_at = perf_counter()
        source = Path(source_path)
        resolved_corpus_id = slugify(corpus_id or title or source.stem)
        logger.info(
            "corpus.ingest.start corpus_id=%s chunk_size=%s chunk_overlap=%s "
            "max_chunks=%s max_chars=%s clean_source=%s embedding_model=%s",
            resolved_corpus_id,
            chunk_size,
            chunk_overlap,
            max_chunks,
            max_chars,
            clean_source,
            self.settings.active_embedding_model,
        )
```

For validation and duplicate checks, log only the type before raising:

```python
        validation = self.validate_source(source, chunk_size, chunk_overlap, max_chars)
        if not validation.success:
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=ValueError duration_ms=%s",
                resolved_corpus_id,
                duration_ms(started_at),
            )
            raise ValueError("; ".join(validation.errors))

        if self.registry.exists(resolved_corpus_id):
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=FileExistsError duration_ms=%s",
                resolved_corpus_id,
                duration_ms(started_at),
            )
            raise FileExistsError(f"Corpus already exists: {resolved_corpus_id}")
```

Do not retain the old duplicate definitions of `source`, `validation`, or
`resolved_corpus_id`. Immediately before returning the completed `CorpusInfo`,
log:

```python
            logger.info(
                "corpus.ingest.end corpus_id=%s chunks=%s embedding_model=%s duration_ms=%s",
                resolved_corpus_id,
                len(chunks),
                self.settings.active_embedding_model,
                duration_ms(started_at),
            )
            return info
```

In the existing `except Exception` cleanup block, bind the exception and log
only its class:

```python
        except Exception as exc:
            if created_corpus_dir and not saved_info:
                shutil.rmtree(corpus_dir, ignore_errors=True)
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=%s duration_ms=%s",
                resolved_corpus_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise
```

- [ ] **Step 4: Log session persistence, rehearsal, and take lifecycle boundaries**

In `storylab/rag_lab/session_service.py`, import:

```python
import logging
from time import perf_counter

from storylab.rag_lab.runtime_logging import duration_ms


logger = logging.getLogger(__name__)
```

In `create_from_json_file()`, log only after successful validation and phase
checks:

```python
        logger.info(
            "session.load session_id=%s status=%s path=%s",
            session.session_id,
            session.status,
            Path(path),
        )
        return session
```

In `save_to_json_file()`, log after the write succeeds:

```python
        logger.info(
            "session.save session_id=%s status=%s path=%s",
            session.session_id,
            session.status,
            output_path,
        )
        return output_path
```

In `start_rehearsal()`, after validation of effective settings and before
creating `AsyncLimits`, add:

```python
        started_at = perf_counter()
        logger.info(
            "rehearsal.start session_id=%s actors=%s top_k=%s evidence_categories=%s",
            session.session_id,
            len(session.actors),
            effective_top_k,
            effective_evidence_category_count,
        )
```

Wrap only the existing `asyncio.gather(...)` operation:

```python
        try:
            results = list(
                await asyncio.gather(
                    *(
                        self._rehearse_actor(
                            actor,
                            session.scene,
                            top_k=effective_top_k,
                            evidence_category_count=effective_evidence_category_count,
                            limits=limits,
                        )
                        for actor in session.actors
                    )
                )
            )
        except Exception as exc:
            logger.warning(
                "rehearsal.error session_id=%s error=%s duration_ms=%s",
                session.session_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise
```

After session mutation succeeds, before returning:

```python
        logger.info(
            "rehearsal.end session_id=%s actors=%s duration_ms=%s",
            session.session_id,
            len(results),
            duration_ms(started_at),
        )
        return session
```

In `run_take()`, after validating `resolved_max_turns`, start the safe summary:

```python
        started_at = perf_counter()
        logger.info(
            "take.start session_id=%s scene_id=%s max_turns=%s",
            session.session_id,
            session.scene.scene_id,
            resolved_max_turns,
        )
```

Wrap the existing `self.take_manager.run_take(...)` call:

```python
        try:
            take_result = await self.take_manager.run_take(
                actors=session.actors,
                instructions=instructions,
                scene=session.scene,
                max_turns=resolved_max_turns,
                actor_llm_settings=actor_llm_settings,
                director_instruction=director_instruction,
                on_turn=on_turn,
            )
        except Exception as exc:
            logger.warning(
                "take.error session_id=%s scene_id=%s error=%s duration_ms=%s",
                session.session_id,
                session.scene.scene_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise
```

After saving `latest_take_result` and status:

```python
        logger.info(
            "take.end session_id=%s scene_id=%s turns=%s duration_ms=%s",
            session.session_id,
            session.scene.scene_id,
            take_result.max_turns,
            duration_ms(started_at),
        )
        return session
```

- [ ] **Step 5: Run lifecycle tests and static checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_corpus_service.py tests/test_session_service.py tests/test_rehearsal.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/corpus_service.py storylab/rag_lab/session_service.py tests/test_corpus_service.py tests/test_session_service.py
.\.venv\Scripts\pyright.exe storylab/rag_lab/corpus_service.py storylab/rag_lab/session_service.py tests/test_corpus_service.py tests/test_session_service.py
```

Expected: all pass. Existing operation behavior and persisted session/corpus
data are unchanged apart from corrected active embedding-model metadata when a
configured remote backend cannot be used.

- [ ] **Step 6: Commit lifecycle logs**

```powershell
git add storylab/rag_lab/corpus_service.py storylab/rag_lab/session_service.py tests/test_corpus_service.py tests/test_session_service.py
git commit -m "Log corpus and session lifecycle operations"
```

### Task 5: Add One Startup Log-Level Control Across CLI And Streamlit

**Files:**
- Modify: `scripts/ingest_corpus.py`
- Modify: `scripts/run_experiment.py`
- Modify: `scripts/run_session.py`
- Modify: `scripts/run_producer_agent.py`
- Modify: `char_lab_streamlit/app.py`
- Modify: `char_lab_streamlit/state.py`
- Create: `tests/test_logging_controls.py`
- Modify: `tests/test_run_producer_agent.py`
- Modify: `tests/test_char_lab_state.py`

- [ ] **Step 1: Write failing flag and Streamlit configuration tests**

Create `tests/test_logging_controls.py`:

```python
from char_lab_streamlit.app import parse_args as parse_streamlit_args
from scripts.ingest_corpus import parse_args as parse_ingest_args
from scripts.run_experiment import parse_args as parse_experiment_args
from scripts.run_producer_agent import parse_args as parse_producer_args
from scripts.run_session import parse_args as parse_session_args


def test_log_level_defaults_to_warning_for_every_entry_point() -> None:
    assert parse_ingest_args(["--source", "book.txt", "--title", "Book"]).log_level == "WARNING"
    assert parse_experiment_args(["generate_turn", "--input", "input.json"]).log_level == "WARNING"
    assert parse_producer_args([]).log_level == "WARNING"
    assert parse_session_args(["start_rehearsal_from_draft", "--input", "session.json"]).log_level == "WARNING"
    assert parse_streamlit_args([]).log_level == "WARNING"


def test_log_level_accepts_info_for_every_entry_point() -> None:
    assert parse_ingest_args(["--source", "book.txt", "--title", "Book", "--log-level", "INFO"]).log_level == "INFO"
    assert parse_experiment_args(["generate_turn", "--input", "input.json", "--log-level", "INFO"]).log_level == "INFO"
    assert parse_producer_args(["--log-level", "INFO"]).log_level == "INFO"
    assert parse_session_args(["start_rehearsal_from_draft", "--input", "session.json", "--log-level", "INFO"]).log_level == "INFO"
    assert parse_streamlit_args(["--log-level", "INFO"]).log_level == "INFO"
```

Change `tests/test_run_producer_agent.py`:

```python
def test_parse_args_defaults_session_phase_and_logging_to_safe_values():
    args = parse_args([])

    assert args.session == DEFAULT_SESSION_PATH
    assert args.phase == "draft"
    assert args.log_level == "WARNING"
```

Add to `tests/test_char_lab_state.py`:

```python
import logging


def test_start_session_logs_safe_configuration_once(tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "ready"
    saved_session.latest_take_result = None
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.runtime_logging"):
        state.start_session(session_state, settings)

    assert caplog.text.count("config.ready") == 1
```

- [ ] **Step 2: Run the new control tests and confirm flags/config logging are missing**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_logging_controls.py tests/test_run_producer_agent.py tests/test_char_lab_state.py -q
```

Expected: tests fail because three scripts and Streamlit do not accept
`--log-level`, ProducerAgent currently defaults to `INFO`, and session startup
does not emit `config.ready`.

- [ ] **Step 3: Add shared flag parsing and configuration to each CLI**

In each script, import the required helpers:

```python
from storylab.rag_lab.config import load_settings
from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)
```

In `scripts/ingest_corpus.py`, make argument parsing testable and pass loaded
settings into the service:

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a local text corpus into StoryLab RAG Lab."
    )
    # retain existing arguments
    add_log_level_argument(parser)
    return parser.parse_args(argv)


async def _run_ingest(args: argparse.Namespace, settings) -> None:
    service = CorpusService(settings=settings)
    # retain existing create_corpus call and print


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    asyncio.run(_run_ingest(args, settings))
```

In `scripts/run_experiment.py`, change its argument parser and executable
boundary:

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one StoryLab experiment.")
    parser.add_argument("operation", choices=sorted(OPERATION_SPECS))
    parser.add_argument("--input", required=True, type=Path)
    add_log_level_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    output_path = asyncio.run(
        ExperimentRunner(settings=settings).run(args.operation, args.input)
    )
    print(output_path)
```

In `scripts/run_session.py`, configure a settings-backed service at the
boundary and pass it through the existing injectable interface:

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StoryLab session functions.")
    parser.add_argument(
        "operation",
        choices=["start_rehearsal_from_draft", "start_rehearsal_from_ready"],
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    add_log_level_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    service = SessionService(settings=settings)
    operations = {
        "start_rehearsal_from_draft": start_rehearsal_from_draft,
        "start_rehearsal_from_ready": start_rehearsal_from_ready,
    }
    output_path = asyncio.run(
        operations[args.operation](args.input, args.output, service=service)
    )
    print(output_path)
```

In `scripts/run_producer_agent.py`, remove its direct `logging` setup, use the
shared parser helper instead of the current free-form argument, and share one
settings object:

```python
    add_log_level_argument(parser)
```

```python
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    service = SessionService(settings=settings)
    session = service.create_from_json_file(args.session, phase=args.phase)
    agent = ProducerAgent(
        session=session,
        session_service=service,
        settings=settings,
    )
    asyncio.run(run_loop(agent))
```

- [ ] **Step 4: Configure Streamlit from startup arguments and log configuration only when starting a session**

In `char_lab_streamlit/app.py`, import:

```python
import argparse

from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
)
```

Add this parser above `main()`:

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    args, _ = parser.parse_known_args(argv)
    return args
```

Configure logging at server-script execution:

```python
def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    st.set_page_config(page_title="Char Lab", layout="wide")
    settings = load_settings()
    # retain the rest of main()
```

In `char_lab_streamlit/state.py`, import:

```python
from storylab.rag_lab.runtime_logging import log_config_ready
```

After `collect_editable_config()` succeeds in `start_session()`, before
constructing services, add:

```python
    log_config_ready(settings)
```

This call runs only when the user presses `Start session`; it is not emitted on
each Streamlit rerun.

- [ ] **Step 5: Run all startup-control and affected application tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_logging_controls.py tests/test_run_producer_agent.py tests/test_run_session.py tests/test_run_experiment.py tests/test_char_lab_app.py tests/test_char_lab_state.py -q
.\.venv\Scripts\ruff.exe check scripts char_lab_streamlit tests/test_logging_controls.py tests/test_run_producer_agent.py tests/test_char_lab_state.py
.\.venv\Scripts\pyright.exe scripts char_lab_streamlit tests/test_logging_controls.py tests/test_run_producer_agent.py tests/test_char_lab_state.py
```

Expected: tests pass and `--log-level WARNING` is the single default startup
behavior across all operational entry points.

- [ ] **Step 6: Commit startup controls**

```powershell
git add scripts/ingest_corpus.py scripts/run_experiment.py scripts/run_session.py scripts/run_producer_agent.py char_lab_streamlit/app.py char_lab_streamlit/state.py tests/test_logging_controls.py tests/test_run_producer_agent.py tests/test_char_lab_state.py
git commit -m "Add startup control for local runtime logs"
```

### Task 6: Document Usage And Verify The Whole Change

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document the one log-level switch**

After the Streamlit run command in `README.md`, add:

````markdown
To enable concise local runtime logs for configuration, model calls, tools,
retrieval, rehearsal, and takes, pass `--log-level INFO` as a Streamlit script
argument:

```powershell
.\.venv\Scripts\streamlit.exe run char_lab_streamlit\app.py -- --log-level INFO
```

Routine lifecycle logging defaults to `WARNING`; logs do not include prompts,
generated dialogue, retrieved source text, director instructions, or API keys.
````

After the ProducerAgent CLI command, add:

````markdown
All operational scripts accept the same startup logging option:

```powershell
python scripts/run_producer_agent.py --session preset/sample_runtime_session.json --phase draft --log-level INFO
python scripts/run_experiment.py generate_turn --input experiment_input_templates/generate_turn_input.json --log-level INFO
python scripts/run_session.py start_rehearsal_from_draft --input preset/sample_runtime_session.json --log-level INFO
python scripts/ingest_corpus.py --source path\to\book.txt --title "Book Title" --log-level INFO
```
````

- [ ] **Step 2: Check documentation formatting**

Run:

```powershell
git diff --check
git diff -- README.md
```

Expected: no whitespace errors; the README contains the Streamlit `--`
separator and the shared CLI option.

- [ ] **Step 3: Run the normal verification workflow**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pyright.exe
```

Expected: all repository tests pass; Ruff and Pyright report no errors.

- [ ] **Step 4: Inspect changed files and ensure no unrelated data is included**

Run:

```powershell
git status --short --untracked-files=all
git diff --stat HEAD
git diff --name-only HEAD
```

Expected: only implementation, test, and README files from this plan are
modified. Existing untracked files such as `runs/sessions/new format.json`
remain uncommitted and are not added.

- [ ] **Step 5: Commit documentation**

```powershell
git add README.md
git commit -m "Document local runtime logging controls"
```

## Verification Checklist

- [ ] `LocalInvocationCallback` logs chat model lifecycle metadata only, using
  per-`run_id` timing state that tolerates concurrent rehearsal generation.
- [ ] Actor, pre-read, post-read, and ProducerAgent model paths all pass safe
  callback metadata.
- [ ] Producer tools retain `ProducerToolEvent` behavior and no longer log
  `director_instruction` or arbitrary argument dictionaries.
- [ ] Corpus, retrieval, session, rehearsal, and take summaries log operation
  facts rather than content.
- [ ] Embedding labels describe the actual remote-or-fallback backend in use.
- [ ] `--log-level WARNING` is the default and `--log-level INFO` enables the
  concise logs in scripts and Streamlit startup.
- [ ] Experiment wrappers, prompts, session schema, corpus schema, and UI
  event rendering have not been changed for logging.
- [ ] `pytest -q`, `ruff check .`, and `pyright` pass in the local virtual
  environment.
