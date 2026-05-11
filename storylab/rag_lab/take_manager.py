from __future__ import annotations

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    RecentDialogueEntry,
    Scene,
    TakeResult,
)


class TakeManager:
    def __init__(self, actor_service: ActorService | None = None) -> None:
        self.actor_service = actor_service or ActorService()

    def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
    ) -> TakeResult:
        if not actors:
            raise ValueError("actors is required")
        if max_turns <= 0:
            raise ValueError("max_turns must be greater than zero")
        if len(instructions) != len(actors):
            raise ValueError("instructions must have the same length as actors")

        turns = []
        recent_dialogue: list[RecentDialogueEntry] = []
        for turn_index in range(max_turns):
            actor_index = turn_index % len(actors)
            actor = actors[actor_index]
            instruction = instructions[actor_index]
            turn = self.actor_service.generate_turn(
                actor,
                instruction,
                scene,
                recent_dialogue,
            )
            turns.append(turn)
            recent_dialogue.append(
                RecentDialogueEntry(
                    dialogue_number=turn_index + 1,
                    actor_id=actor.actor_id,
                    character_name=actor.character_name,
                    turn=turn,
                )
            )

        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            turns=turns,
            recent_dialogue=recent_dialogue,
        )
