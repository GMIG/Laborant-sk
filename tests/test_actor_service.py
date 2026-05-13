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
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    SourceReference,
)


def _settings(tmp_path: Path, *, model: str | None = "actor-model") -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key" if model else None,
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


def test_actor_service_uses_prompt_file_and_runtime_human_input(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            captured["tools"] = tools
            return self

        def invoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: looks toward the door\nLINE: We should wait."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path, "constructor_prompt.md"),
    )

    turn = service.generate_turn(_actor(), _instruction())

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
    assert "proposed_conversation_item:" in messages[1].content
    assert "propose_conversation_item" in str(captured["tools"])
    assert captured["kwargs"]["model"] == "actor-model"


def test_actor_service_sends_proposed_conversation_item_and_binds_tool(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            captured["tools"] = tools
            return self

        def invoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: [none]\nLINE: Say it."
                tool_calls: list[dict[str, Any]] = []

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(
        _actor(),
        _instruction(),
        proposed_conversation_item="the old photograph",
    )

    messages = cast(list[Any], captured["messages"])
    assert "proposed_conversation_item:" in messages[1].content
    assert "the old photograph" in messages[1].content
    assert "propose_conversation_item" in str(captured["tools"])
    assert turn.proposed_conversation_item == ""


def test_actor_service_extracts_proposed_conversation_item_tool_call(
    tmp_path, monkeypatch
):
    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> object:
            class Response:
                content = "ACTION: lifts the photograph\nLINE: Look at this."
                tool_calls = [
                    {
                        "name": "propose_conversation_item",
                        "args": {
                            "proposed_conversation_item": "the old photograph"
                        },
                    }
                ]

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(_actor(), _instruction())

    assert turn.action == "lifts the photograph"
    assert turn.line == "Look at this."
    assert turn.proposed_conversation_item == "the old photograph"


def test_actor_service_invokes_tool_then_requests_actor_turn_when_content_empty(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> object:
            captured.setdefault("messages", []).append(messages)

            class ToolCallResponse:
                content = ""
                tool_calls = [
                    {
                        "name": "propose_conversation_item",
                        "args": {
                            "proposed_conversation_item": "the old photograph"
                        },
                        "id": "call_1",
                    }
                ]

            class ActorTurnResponse:
                content = "ACTION: lifts the photograph\nLINE: Look at this."
                tool_calls: list[dict[str, Any]] = []

            if len(captured["messages"]) == 1:
                return ToolCallResponse()
            return ActorTurnResponse()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(_actor(), _instruction())

    followup_messages = cast(list[Any], captured["messages"][1])
    assert len(captured["messages"]) == 2
    assert followup_messages[-1].content == "the old photograph"
    assert followup_messages[-1].tool_call_id == "call_1"
    assert turn.action == "lifts the photograph"
    assert turn.line == "Look at this."
    assert turn.proposed_conversation_item == "the old photograph"


def test_actor_service_merges_actor_turn_constructor_actor_and_explicit_settings(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> object:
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

        def invoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    prompt_path = _prompt_path(tmp_path)
    service = ActorService(settings=_settings(tmp_path))
    prompt_path.write_text("UPDATED PROMPT BEFORE INVOCATION", encoding="utf-8")

    service.generate_turn(_actor(), _instruction())

    messages = cast(list[Any], captured["messages"])
    assert messages[0].content == "UPDATED PROMPT BEFORE INVOCATION"


def test_actor_service_omits_reasoning_when_not_configured(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> object:
            class Response:
                content = "ACTION: [none]\nLINE: [silence]"

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    service.generate_turn(_actor(), _instruction())

    assert "reasoning" not in captured["kwargs"]


def test_actor_service_sends_scene_and_recent_dialogue_context(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            return self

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

        def bind_tools(self, tools: object) -> object:
            return self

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
