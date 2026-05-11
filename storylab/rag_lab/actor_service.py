from __future__ import annotations

import re
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import SecretStr

from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    RecentDialogueEntry,
    Scene,
)


def _actor_human_input() -> str:
    return (
        "character_name: {character_name}\n\n"
        "actor_instructions:\n"
        "{actor_instructions}\n\n"
        "scene_state:\n"
        "{scene_state}\n\n"
        "recent_dialogue:\n"
        "{recent_dialogue}"
    )


def _format_scene_state(scene: Scene | None) -> str:
    if scene is None:
        return ""

    lines = [f"scene_id: {scene.scene_id}"]
    if scene.description:
        lines.append(f"description: {scene.description}")
    if scene.stage_description:
        lines.append(f"stage_description: {scene.stage_description}")
    if scene.surroundings:
        lines.append(f"surroundings: {scene.surroundings}")
    if scene.premise:
        lines.append(f"premise: {scene.premise}")
    if scene.initial_conversation_item:
        lines.append(
            f"initial_conversation_item: {scene.initial_conversation_item}"
        )
    if scene.constraints:
        lines.append("constraints:")
        lines.extend(f"- {constraint}" for constraint in scene.constraints)
    return "\n".join(lines)


def _format_recent_dialogue(
    recent_dialogue: list[RecentDialogueEntry] | None,
) -> str:
    if not recent_dialogue:
        return ""

    return "\n\n".join(
        (
            f"{entry.dialogue_number}. {entry.character_name}\n"
            f"   ACTION: {entry.turn.action}\n"
            f"   LINE: {entry.turn.line}"
        )
        for entry in recent_dialogue
    )


class ActorService:
    def __init__(
        self,
        settings: Settings | None = None,
        prompt_path: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.prompt_path = (
            Path(prompt_path)
            if prompt_path is not None
            else self.settings.project_root / "prompts" / "take_actor_prompt.md"
        )

    def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
    ) -> ActorTurn:
        model = actor.model_name or self.settings.chat_model
        api_key = self.settings.openrouter_api_key
        if not model or not api_key:
            raise RuntimeError("actor turn model unavailable")

        system_prompt = self.prompt_path.read_text(encoding="utf-8")
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", _actor_human_input()),
            ]
        )
        messages = prompt.format_messages(
            character_name=actor.character_name,
            actor_instructions=instruction.instruction,
            scene_state=_format_scene_state(scene),
            recent_dialogue=_format_recent_dialogue(recent_dialogue),
        )

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=self.settings.openrouter_base_url,
            temperature=(
                actor.temperature
                if actor.temperature is not None
                else self.settings.temperature
            ),
            max_completion_tokens=self.settings.max_tokens,
        )
        response = chat.invoke(messages)
        raw_reply = str(response.content).strip()
        return self._parse_actor_turn(raw_reply)

    @staticmethod
    def _parse_actor_turn(raw_reply: str) -> ActorTurn:
        action_match = re.search(r"^\s*ACTION:\s*(.+?)\s*$", raw_reply, re.MULTILINE)
        line_match = re.search(r"^\s*LINE:\s*(.+?)\s*$", raw_reply, re.MULTILINE)
        if not action_match or not line_match:
            raise ValueError("actor turn response must contain ACTION and LINE")

        action = action_match.group(1).strip()
        line = line_match.group(1).strip()
        if not action or not line:
            raise ValueError("actor turn ACTION and LINE must be non-empty")

        return ActorTurn(raw_reply=raw_reply, action=action, line=line)
