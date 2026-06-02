from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    SourceReference,
)


def _run(coro):
    return asyncio.run(coro)


def _settings(tmp_path: Path, *, model: str | None = "actor-model") -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key" if model else None,
        ollama_base_url="http://ollama.example:11434",
        actor_turn=LLMSettings(
            model=model,
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("take_actor_prompt.md"),
        ),
    )


def _prompt_path(tmp_path: Path, name: str = "take_actor_prompt.md") -> Path:
    prompt_path = tmp_path / name
    prompt_path.write_text(f"STATIC PROMPT FROM {name}", encoding="utf-8")
    return prompt_path


def _actor() -> ActorConfig:
    return ActorConfig(
        actor_id="actor-anna",
        character_name="Actor Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )


def _instruction() -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="Use restraint as pressure, not exposition.",
        supporting_sources=[
            SourceReference(
                actor_id="actor-anna",
                corpus_id="corpus-a",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )


def test_actor_service_uses_prompt_file_and_runtime_human_input(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            captured["tools"] = tools
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config

            class Response:
                content = "ACTION: looks toward the door\nLINE: We should wait."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path, "constructor_prompt.md"),
    )

    turn = _run(service.generate_turn(_actor(), _instruction()))

    messages = cast(list[Any], captured["messages"])
    assert isinstance(turn, ActorTurn)
    assert turn.raw_reply == "ACTION: looks toward the door\nLINE: We should wait."
    assert turn.action == "looks toward the door"
    assert turn.line == "We should wait."
    assert messages[0].content == "STATIC PROMPT FROM constructor_prompt.md"
    assert "character_name: Actor Anna" in messages[1].content
    assert "actor_instructions:" in messages[1].content
    assert "Use restraint as pressure, not exposition." in messages[1].content
    assert "scene_state:" in messages[1].content
    assert "recent_dialogue:" in messages[1].content
    assert "take_director_instruction:" in messages[1].content
    assert "proposed_conversation_item:" not in messages[1].content
    assert "tools" not in captured
    assert captured["kwargs"]["model"] == "actor-model"
    assert cast(dict[str, Any], captured["config"])["metadata"] == {
        "phase": "actor_turn",
        "actor_id": "actor-anna",
        "provider": "openrouter",
        "model": "actor-model",
    }


def test_actor_service_sends_take_director_instruction_as_separate_input(
    tmp_path,
    monkeypatch,
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: folds the cloth\nLINE: Leave it there."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    _run(
        service.generate_turn(
            _actor(),
            _instruction(),
            director_instruction="make the refusal quieter",
        )
    )

    human_content = cast(list[Any], captured["messages"])[1].content
    assert "take_director_instruction:" in human_content
    assert "make the refusal quieter" in human_content


def test_actor_service_merges_actor_turn_constructor_actor_and_explicit_settings(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    actor = _actor()
    actor.llm_settings = LLMSettings(
        model="actor-model",
        temperature=0.7,
        max_tokens=111,
        prompt_path=_prompt_path(tmp_path, "actor_prompt.md"),
    )
    service = ActorService(
        settings=_settings(tmp_path, model="settings-model"),
        prompt_path=_prompt_path(tmp_path, "constructor_prompt.md"),
    )

    _run(
        service.generate_turn(
            actor,
            _instruction(),
            llm_settings=LLMSettings(
                model="explicit-model",
                max_tokens=222,
                prompt_path=_prompt_path(tmp_path, "explicit_prompt.md"),
                reasoning={"effort": "low"},
            ),
        )
    )

    messages = cast(list[Any], captured["messages"])
    assert messages[0].content == "STATIC PROMPT FROM explicit_prompt.md"
    assert captured["kwargs"]["model"] == "explicit-model"
    assert captured["kwargs"]["temperature"] == 0.7
    assert captured["kwargs"]["max_completion_tokens"] == 222
    assert captured["kwargs"]["reasoning"] == {"effort": "low"}


def test_actor_service_reads_effective_prompt_path_at_invocation_time(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    prompt_path = _prompt_path(tmp_path)
    service = ActorService(settings=_settings(tmp_path))
    prompt_path.write_text("UPDATED PROMPT BEFORE INVOCATION", encoding="utf-8")

    _run(service.generate_turn(_actor(), _instruction()))

    messages = cast(list[Any], captured["messages"])
    assert messages[0].content == "UPDATED PROMPT BEFORE INVOCATION"


def test_actor_service_omits_reasoning_when_not_configured(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    _run(service.generate_turn(_actor(), _instruction()))

    assert "reasoning" not in captured["kwargs"]


def test_actor_service_uses_ollama_without_openrouter_api_key(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}
    fake_module = types.ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: listens at the window\nLINE: I hear it."

            return Response()

    setattr(fake_module, "ChatOllama", FakeChatOllama)
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)
    settings = _settings(tmp_path)
    settings.openrouter_api_key = None
    settings.actor_turn = LLMSettings(
        provider="ollama",
        model="llama3.1",
        temperature=0.1,
        max_tokens=123,
        prompt_path=Path("take_actor_prompt.md"),
        reasoning={"effort": "low"},
    )
    service = ActorService(
        settings=settings,
        prompt_path=_prompt_path(tmp_path),
    )

    turn = _run(service.generate_turn(_actor(), _instruction()))

    assert turn.line == "I hear it."
    assert captured["kwargs"] == {
        "model": "llama3.1",
        "base_url": "http://ollama.example:11434",
        "temperature": 0.1,
        "num_predict": 123,
    }


def test_actor_service_sends_scene_and_recent_dialogue_context(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: folds her hands\nLINE: Then speak plainly."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )
    scene = Scene(
        scene_id="scene-1",
        description="A private room after a public slight.",
        surroundings="A lamp burns low.",
        premise="Anna and Vronsky test each other.",
        initial_conversation_item="the insult at dinner",
        constraints=["Do not resolve the conflict."],
    )
    recent_dialogue = [
        RecentDialogueEntry(
            dialogue_number=1,
            actor_id="actor-vronsky",
            character_name="Actor Vronsky",
            turn=ActorTurn(
                raw_reply="ACTION: [none]\nLINE: Wait for what?",
                action="[none]",
                line="Wait for what?",
            ),
        )
    ]

    _run(service.generate_turn(_actor(), _instruction(), scene, recent_dialogue))

    messages = cast(list[Any], captured["messages"])
    human_content = messages[1].content
    assert "scene_state:" in human_content
    assert "scene_id: scene-1" in human_content
    assert "description: A private room after a public slight." in human_content
    assert "surroundings: A lamp burns low." in human_content
    assert "premise: Anna and Vronsky test each other." in human_content
    assert "initial_conversation_item: the insult at dinner" in human_content
    assert "- Do not resolve the conflict." in human_content
    assert "recent_dialogue:" in human_content
    assert "1. Actor Vronsky" in human_content
    assert "ACTION: [none]" in human_content
    assert "LINE: Wait for what?" in human_content


def test_actor_service_requires_configured_model(tmp_path):
    service = ActorService(
        settings=_settings(tmp_path, model=None),
        prompt_path=_prompt_path(tmp_path),
    )

    with pytest.raises(RuntimeError, match="actor turn model unavailable"):
        _run(service.generate_turn(_actor(), _instruction()))


def test_actor_service_rejects_malformed_actor_output(tmp_path, monkeypatch):
    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def bind_tools(self, tools: object) -> object:
            return self

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            class Response:
                content = "I will answer in prose instead."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    with pytest.raises(ValueError, match="must contain ACTION and LINE"):
        _run(service.generate_turn(_actor(), _instruction()))
