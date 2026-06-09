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
