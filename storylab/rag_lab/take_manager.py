from __future__ import annotations

from collections.abc import Callable

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    TakeResult,
)


class TakeManager:
    def __init__(self, actor_service: ActorService | None = None) -> None:
        self.actor_service: ActorService = (
            actor_service if actor_service is not None else ActorService()
        )

    async def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, LLMSettings] | None = None,
        director_instruction: str = "",
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> TakeResult:
        if not actors:
            raise ValueError("actors is required")
        if max_turns <= 0:
            raise ValueError("max_turns must be greater than zero")
        if len(instructions) != len(actors):
            raise ValueError("instructions must have the same length as actors")
        actor_ids = {actor.actor_id for actor in actors}
        unknown_actor_ids = set(actor_llm_settings or {}) - actor_ids
        if unknown_actor_ids:
            unknown_actor_id = sorted(unknown_actor_ids)[0]
            raise ValueError(
                f"unknown actor_llm_settings actor_id: {unknown_actor_id}"
            )

        recent_dialogue: list[RecentDialogueEntry] = []
        resolved_actor_llm_settings: dict[str, LLMSettings] = (
            actor_llm_settings or {}
        )
        for turn_index in range(max_turns):
            actor_index = turn_index % len(actors)
            actor = actors[actor_index]
            instruction = instructions[actor_index]
            turn = await self.actor_service.generate_turn(
                actor=actor,
                instruction=instruction,
                scene=scene,
                recent_dialogue=recent_dialogue,
                llm_settings=resolved_actor_llm_settings.get(actor.actor_id),
                director_instruction=director_instruction,
            )
            entry = RecentDialogueEntry(
                dialogue_number=turn_index + 1,
                actor_id=actor.actor_id,
                character_name=actor.character_name,
                turn=turn,
            )
            recent_dialogue.append(entry)
            if on_turn is not None:
                on_turn(entry)

        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            recent_dialogue=recent_dialogue,
        )
