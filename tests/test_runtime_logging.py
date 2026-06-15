from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from char_lab.config import Settings
from char_lab.models import LLMSettings
from char_lab.runtime_logging import (
    LocalInvocationCallback,
    configure_runtime_logging,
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

    with caplog.at_level(logging.INFO, logger="lab_core.runtime_logging"):
        _run(
            callback.on_chat_model_start(
                {},
                [[HumanMessage(content="SECRET PROMPT")]],
                run_id=run_id,
                metadata=metadata,
            )
        )
        _run(callback.on_llm_end(response, run_id=run_id))

    assert (
        "llm.start phase=actor_turn actor_id=actor-anna provider=ollama model=llama3.1"
    ) in caplog.text
    assert "llm.end phase=actor_turn actor_id=actor-anna" in caplog.text
    assert "total_tokens=17" in caplog.text
    assert "SECRET PROMPT" not in caplog.text
    assert "SECRET OUTPUT" not in caplog.text


def test_callback_error_logs_type_not_exception_message(caplog) -> None:
    callback = LocalInvocationCallback()
    run_id = uuid4()

    with caplog.at_level(logging.WARNING, logger="lab_core.runtime_logging"):
        _run(
            callback.on_chat_model_start(
                {},
                [[]],
                run_id=run_id,
                metadata={
                    "phase": "rehearsal_pre_read",
                    "actor_id": "actor-anna",
                },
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

    with caplog.at_level(logging.INFO, logger="lab_core.runtime_logging"):
        _run(
            callback.on_chat_model_start(
                {},
                [[]],
                run_id=anna_run,
                metadata={"phase": "actor_turn", "actor_id": "anna"},
            )
        )
        _run(
            callback.on_chat_model_start(
                {},
                [[]],
                run_id=vronsky_run,
                metadata={"phase": "actor_turn", "actor_id": "vronsky"},
            )
        )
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

    assert config.get("metadata") == {
        "phase": "rehearsal_post_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "model-a",
    }
    callbacks = config.get("callbacks")
    assert isinstance(callbacks, list)
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], LocalInvocationCallback)


def test_log_config_ready_does_not_expose_key_value(caplog, tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        runs_dir=tmp_path / "runs",
        openrouter_api_key="SECRET-KEY",
        embedding_model="remote-embedding",
        actor_turn=LLMSettings(provider="ollama", model="llama3.1"),
        producer_agent=LLMSettings(model="producer-model"),
    )

    with caplog.at_level(logging.INFO, logger="char_lab.runtime_logging"):
        log_config_ready(settings)

    assert "config.ready" in caplog.text
    assert "actor_provider=ollama" in caplog.text
    assert "embedding_model=remote-embedding" in caplog.text
    assert "openrouter_key_present=True" in caplog.text
    assert "SECRET-KEY" not in caplog.text


def test_configure_runtime_logging_enables_session_viewer_namespace() -> None:
    configure_runtime_logging("INFO")

    assert logging.getLogger("char_lab_session_viewer").level == logging.INFO
