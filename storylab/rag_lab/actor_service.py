from __future__ import annotations

import re
from pathlib import Path

from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from pydantic import SecretStr

from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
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
        "{recent_dialogue}\n\n"
        "proposed_conversation_item:\n"
        "{proposed_conversation_item}"
    )


@tool
def propose_conversation_item(proposed_conversation_item: str) -> str:
    """Propose one dramatic conversation item for later turns in this take."""
    return proposed_conversation_item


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
        self._constructor_llm_settings = (
            LLMSettings(prompt_path=Path(prompt_path))
            if prompt_path is not None
            else None
        )

    @property
    def prompt_path(self) -> Path:
        settings = merge_llm_settings(
            self.settings.actor_turn,
            self._constructor_llm_settings,
        )
        if settings.prompt_path is None:
            return self.settings.project_root / "prompts" / "take_actor_prompt.md"
        return self._resolve_prompt_path(settings.prompt_path)

    def resolve_turn_llm_settings(
        self,
        actor: ActorConfig,
        llm_settings: LLMSettings | None = None,
    ) -> LLMSettings:
        resolved = merge_llm_settings(
            self.settings.actor_turn,
            self._constructor_llm_settings,
            actor.llm_settings,
            llm_settings,
        )
        if resolved.prompt_path is not None:
            resolved = resolved.model_copy(
                update={"prompt_path": self._resolve_prompt_path(resolved.prompt_path)}
            )
        return resolved

    def _resolve_prompt_path(self, prompt_path: Path) -> Path:
        if prompt_path.is_absolute():
            return prompt_path
        return self.settings.project_root / prompt_path

    def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
        llm_settings: LLMSettings | None = None,
        proposed_conversation_item: str = "",
    ) -> ActorTurn:
        settings = self.resolve_turn_llm_settings(actor, llm_settings)
        model = settings.model
        api_key = self.settings.openrouter_api_key
        if not model or not api_key:
            raise RuntimeError("actor turn model unavailable")
        if settings.prompt_path is None:
            raise RuntimeError("actor turn prompt path unavailable")

        system_prompt = settings.prompt_path.read_text(encoding="utf-8")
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
            proposed_conversation_item=proposed_conversation_item,
        )

        from langchain_openai import ChatOpenAI

        chat_kwargs = {
            "model": model,
            "api_key": SecretStr(api_key),
            "base_url": self.settings.openrouter_base_url,
            "temperature": settings.temperature,
            "max_completion_tokens": settings.max_tokens,
        }
        if settings.reasoning is not None:
            chat_kwargs["reasoning"] = settings.reasoning

        chat = ChatOpenAI(**chat_kwargs)
        chat_with_tools = chat.bind_tools([propose_conversation_item])
        response = chat_with_tools.invoke(messages)
        raw_reply = str(response.content).strip()
        proposed_conversation_item = ""
        tool_messages: list[ToolMessage] = []
        for tool_call in getattr(response, "tool_calls", []):
            if tool_call["name"] != "propose_conversation_item":
                continue
            proposed = propose_conversation_item.invoke(tool_call["args"])
            if isinstance(proposed, str) and proposed.strip():
                proposed_conversation_item = proposed.strip()
                tool_messages.append(
                    ToolMessage(
                        content=proposed_conversation_item,
                        name=tool_call["name"],
                        tool_call_id=str(tool_call.get("id") or tool_call["name"]),
                    )
                )
            break

        has_actor_turn = re.search(
            r"^\s*ACTION:\s*.+?\s*$", raw_reply, re.MULTILINE
        ) and re.search(r"^\s*LINE:\s*.+?\s*$", raw_reply, re.MULTILINE)
        if tool_messages and not has_actor_turn:
            response = chat_with_tools.invoke([*messages, response, *tool_messages])
            raw_reply = str(response.content).strip()

        return self._parse_actor_turn(
            raw_reply,
            proposed_conversation_item=proposed_conversation_item,
        )

    @staticmethod
    def _parse_actor_turn(
        raw_reply: str,
        *,
        proposed_conversation_item: str = "",
    ) -> ActorTurn:
        action_match = re.search(r"^\s*ACTION:\s*(.+?)\s*$", raw_reply, re.MULTILINE)
        line_match = re.search(r"^\s*LINE:\s*(.+?)\s*$", raw_reply, re.MULTILINE)
        if not action_match or not line_match:
            raise ValueError("actor turn response must contain ACTION and LINE")

        action = action_match.group(1).strip()
        line = line_match.group(1).strip()
        if not action or not line:
            raise ValueError("actor turn ACTION and LINE must be non-empty")

        return ActorTurn(
            raw_reply=raw_reply,
            action=action,
            line=line,
            proposed_conversation_item=proposed_conversation_item,
        )
