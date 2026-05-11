from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    RecentDialogueEntry,
    Scene,
    SourceReference,
)


def _settings(tmp_path: Path, *, model: str | None = "actor-model") -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        rag_runs_dir=tmp_path / "runs" / "rag_lab",
        openrouter_api_key="test-key" if model else None,
        chat_model=model,
    )


def _prompt_path(tmp_path: Path) -> Path:
    prompt_path = tmp_path / "take_actor_prompt.md"
    prompt_path.write_text("STATIC ACTOR SYSTEM PROMPT", encoding="utf-8")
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


def test_actor_service_uses_prompt_file_and_runtime_human_input(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def invoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: looks toward the door\nLINE: We should wait."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(_actor(), _instruction())

    messages = cast(list[Any], captured["messages"])
    assert isinstance(turn, ActorTurn)
    assert turn.raw_reply == "ACTION: looks toward the door\nLINE: We should wait."
    assert turn.action == "looks toward the door"
    assert turn.line == "We should wait."
    assert messages[0].content == "STATIC ACTOR SYSTEM PROMPT"
    assert "character_name: Actor Anna" in messages[1].content
    assert "actor_instructions:" in messages[1].content
    assert "Use restraint as pressure, not exposition." in messages[1].content
    assert "scene_state:" in messages[1].content
    assert "recent_dialogue:" in messages[1].content
    assert captured["kwargs"]["model"] == "actor-model"


def test_actor_service_uses_actor_model_and_temperature_overrides(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def invoke(self, messages: object) -> object:
            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    actor = _actor()
    actor.model_name = "actor-specific-model"
    actor.temperature = 0.7
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    service.generate_turn(actor, _instruction())

    assert captured["kwargs"]["model"] == "actor-specific-model"
    assert captured["kwargs"]["temperature"] == 0.7


def test_actor_service_sends_scene_and_recent_dialogue_context(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def invoke(self, messages: object) -> object:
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

    service.generate_turn(_actor(), _instruction(), scene, recent_dialogue)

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
        service.generate_turn(_actor(), _instruction())


def test_actor_service_rejects_malformed_actor_output(tmp_path, monkeypatch):
    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def invoke(self, messages: object) -> object:
            class Response:
                content = "I will answer in prose instead."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    with pytest.raises(ValueError, match="must contain ACTION and LINE"):
        service.generate_turn(_actor(), _instruction())
