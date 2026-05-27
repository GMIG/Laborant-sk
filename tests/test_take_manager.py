from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import cast

import pytest

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    SourceReference,
)
from storylab.rag_lab.take_manager import TakeManager


def _run(coro):
    return asyncio.run(coro)


def _actor(actor_id: str, character_name: str) -> ActorConfig:
    return ActorConfig(
        actor_id=actor_id,
        character_name=character_name,
        based_on_character=character_name.removeprefix("Actor "),
        source_corpus_id=f"{actor_id}-corpus",
    )


def _instruction(actor_id: str) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id=f"{actor_id}-instruction",
        instruction=f"Instruction for {actor_id}.",
        supporting_sources=[
            SourceReference(
                actor_id=actor_id,
                corpus_id=f"{actor_id}-corpus",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-11T00:00:00+00:00",
    )


def _scene() -> Scene:
    return Scene(
        scene_id="scene-1",
        premise="Two actors test a fragile subject.",
    )


@dataclass
class ActorCall:
    actor: ActorConfig
    instruction: ActorRehearsalInstruction
    scene: Scene | None
    recent_dialogue: list[RecentDialogueEntry]
    llm_settings: LLMSettings | None
    director_instruction: str


class FakeActorService:
    def __init__(self) -> None:
        self.calls: list[ActorCall] = []

    async def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
        llm_settings: LLMSettings | None = None,
        director_instruction: str = "",
    ) -> ActorTurn:
        self.calls.append(
            ActorCall(
                actor=actor,
                instruction=instruction,
                scene=scene,
                recent_dialogue=list(recent_dialogue or []),
                llm_settings=llm_settings,
                director_instruction=director_instruction,
            )
        )
        turn_number = len(self.calls)
        return ActorTurn(
            raw_reply=f"ACTION: action {turn_number}\nLINE: line {turn_number}",
            action=f"action {turn_number}",
            line=f"line {turn_number}",
        )


def test_take_manager_runs_round_robin_and_accumulates_recent_dialogue():
    actor_service = FakeActorService()
    manager = TakeManager(actor_service=cast(ActorService, actor_service))
    actors = [
        _actor("actor-anna", "Actor Anna"),
        _actor("actor-vronsky", "Actor Vronsky"),
    ]
    instructions = [
        _instruction("actor-anna"),
        _instruction("actor-vronsky"),
    ]
    scene = _scene()

    result = _run(
        manager.run_take(
            actors=actors,
            instructions=instructions,
            scene=scene,
            max_turns=3,
            director_instruction="tighten the room pressure",
        )
    )

    assert [call.actor.actor_id for call in actor_service.calls] == [
        "actor-anna",
        "actor-vronsky",
        "actor-anna",
    ]
    assert [call.instruction.instruction_id for call in actor_service.calls] == [
        "actor-anna-instruction",
        "actor-vronsky-instruction",
        "actor-anna-instruction",
    ]
    assert all(call.scene == scene for call in actor_service.calls)
    assert [call.director_instruction for call in actor_service.calls] == [
        "tighten the room pressure",
        "tighten the room pressure",
        "tighten the room pressure",
    ]
    assert actor_service.calls[0].recent_dialogue == []
    assert [
        entry.dialogue_number
        for entry in actor_service.calls[1].recent_dialogue
    ] == [1]
    assert actor_service.calls[1].recent_dialogue[0].character_name == "Actor Anna"
    assert actor_service.calls[1].recent_dialogue[0].turn.line == "line 1"
    assert [
        entry.dialogue_number
        for entry in actor_service.calls[2].recent_dialogue
    ] == [1, 2]
    assert actor_service.calls[2].recent_dialogue[1].character_name == (
        "Actor Vronsky"
    )
    assert actor_service.calls[2].recent_dialogue[1].turn.action == "action 2"

    assert result.scene_id == "scene-1"
    assert result.max_turns == 3
    assert [entry.dialogue_number for entry in result.recent_dialogue] == [
        1,
        2,
        3,
    ]
    assert [entry.actor_id for entry in result.recent_dialogue] == [
        "actor-anna",
        "actor-vronsky",
        "actor-anna",
    ]
    assert [entry.character_name for entry in result.recent_dialogue] == [
        "Actor Anna",
        "Actor Vronsky",
        "Actor Anna",
    ]
    assert [entry.turn.line for entry in result.recent_dialogue] == [
        "line 1",
        "line 2",
        "line 3",
    ]


def test_take_manager_emits_turn_callback_events_in_generation_order():
    actor_service = FakeActorService()
    manager = TakeManager(actor_service=cast(ActorService, actor_service))
    actors = [
        _actor("actor-anna", "Actor Anna"),
        _actor("actor-vronsky", "Actor Vronsky"),
    ]
    instructions = [
        _instruction("actor-anna"),
        _instruction("actor-vronsky"),
    ]
    events: list[RecentDialogueEntry] = []

    result = _run(
        manager.run_take(
            actors=actors,
            instructions=instructions,
            scene=_scene(),
            max_turns=3,
            on_turn=events.append,
        )
    )

    assert events == result.recent_dialogue
    assert [entry.dialogue_number for entry in events] == [1, 2, 3]
    assert [entry.actor_id for entry in events] == [
        "actor-anna",
        "actor-vronsky",
        "actor-anna",
    ]
    assert [entry.character_name for entry in events] == [
        "Actor Anna",
        "Actor Vronsky",
        "Actor Anna",
    ]
    assert [entry.turn.action for entry in events] == [
        "action 1",
        "action 2",
        "action 3",
    ]
    assert [entry.turn.line for entry in events] == [
        "line 1",
        "line 2",
        "line 3",
    ]
    assert result.scene_id == "scene-1"
    assert result.max_turns == 3
    assert len(result.recent_dialogue) == 3


def test_take_manager_passes_active_actor_llm_settings_by_actor_id():
    actor_service = FakeActorService()
    manager = TakeManager(actor_service=cast(ActorService, actor_service))
    actors = [
        _actor("actor-anna", "Actor Anna"),
        _actor("actor-vronsky", "Actor Vronsky"),
    ]
    anna_settings = LLMSettings(model="anna-model")
    vronsky_settings = LLMSettings(model="vronsky-model")

    _run(
        manager.run_take(
            actors=actors,
            instructions=[
                _instruction("actor-anna"),
                _instruction("actor-vronsky"),
            ],
            scene=_scene(),
            max_turns=3,
            actor_llm_settings={
                "actor-anna": anna_settings,
                "actor-vronsky": vronsky_settings,
            },
        )
    )

    assert [call.llm_settings for call in actor_service.calls] == [
        anna_settings,
        vronsky_settings,
        anna_settings,
    ]


def test_take_manager_rejects_unknown_actor_llm_settings_actor_id():
    manager = TakeManager(actor_service=cast(ActorService, FakeActorService()))

    with pytest.raises(
        ValueError,
        match="unknown actor_llm_settings actor_id",
    ):
        _run(
            manager.run_take(
                actors=[_actor("actor-anna", "Actor Anna")],
                instructions=[_instruction("actor-anna")],
                scene=_scene(),
                max_turns=1,
                actor_llm_settings={
                    "actor-vronsky": LLMSettings(model="vronsky-model")
                },
            )
        )


def test_take_manager_rejects_empty_actors():
    manager = TakeManager(actor_service=cast(ActorService, FakeActorService()))

    with pytest.raises(ValueError, match="actors is required"):
        _run(
            manager.run_take(
                actors=[],
                instructions=[],
                scene=_scene(),
                max_turns=1,
            )
        )


def test_take_manager_rejects_non_positive_max_turns():
    manager = TakeManager(actor_service=cast(ActorService, FakeActorService()))

    with pytest.raises(ValueError, match="max_turns must be greater than zero"):
        _run(
            manager.run_take(
                actors=[_actor("actor-anna", "Actor Anna")],
                instructions=[_instruction("actor-anna")],
                scene=_scene(),
                max_turns=0,
            )
        )


def test_take_manager_rejects_instruction_count_mismatch():
    manager = TakeManager(actor_service=cast(ActorService, FakeActorService()))

    with pytest.raises(
        ValueError,
        match="instructions must have the same length as actors",
    ):
        _run(
            manager.run_take(
                actors=[
                    _actor("actor-anna", "Actor Anna"),
                    _actor("actor-vronsky", "Actor Vronsky"),
                ],
                instructions=[_instruction("actor-anna")],
                scene=_scene(),
                max_turns=1,
            )
        )
