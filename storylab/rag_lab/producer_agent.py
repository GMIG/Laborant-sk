from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from pydantic import SecretStr

from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.models import CoreSession, LLMSettings, ProducerAgentResult


logger = logging.getLogger(__name__)
MISSING_REHEARSAL_MESSAGE = (
    "Cannot run a take before rehearsal instructions exist for every actor. "
    "Start rehearsal first."
)


class ProducerSessionService(Protocol):
    def start_rehearsal(self, session: CoreSession) -> CoreSession: ...

    def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
    ) -> CoreSession: ...


class ProducerAgent:
    def __init__(
        self,
        session: CoreSession,
        session_service: ProducerSessionService,
        settings: Settings | None = None,
        prompt_path: Path | str | None = None,
        agent_app: Any | None = None,
    ) -> None:
        self.session = session
        self.session_service = session_service
        self.settings = settings or load_settings()
        self._constructor_llm_settings = (
            LLMSettings(prompt_path=Path(prompt_path))
            if prompt_path is not None
            else None
        )
        self.chat_history = InMemoryChatMessageHistory()
        self._tool_events: list[tuple[str, str]] = []
        self.tools = self._build_tools()
        self.agent_app = agent_app if agent_app is not None else self._build_agent_app()

    @property
    def tool_names(self) -> list[str]:
        return [tool_item.name for tool_item in self.tools]

    def invoke(self, user_input: str) -> ProducerAgentResult:
        messages = [
            *self.chat_history.messages,
            HumanMessage(content=self._session_state_text()),
            HumanMessage(content=user_input),
        ]
        self._tool_events = []
        try:
            output = self.agent_app.invoke({"messages": messages})
            response_messages = self._extract_messages(output)
            tool_calls = self._extract_tool_calls(response_messages)
            if len(tool_calls) > 1 or len(self._tool_events) > 1:
                message = "ProducerAgent called more than one tool."
                self._record_history(user_input, message)
                return ProducerAgentResult(
                    message=message,
                    session=self.session,
                    tool_error=message,
                )
            if not self._tool_events and tool_calls:
                tool_name, tool_args = tool_calls[0]
                self._invoke_tool(tool_name, tool_args)

            tool_name = self._tool_events[0][0] if self._tool_events else None
            message = (
                self._tool_events[0][1]
                if self._tool_events
                else self._final_ai_message(response_messages)
            )
            self._record_history(user_input, message)
            return ProducerAgentResult(
                message=message,
                session=self.session,
                tool_name=tool_name,
            )
        except Exception as exc:
            message = str(exc)
            logger.warning("ProducerAgent invocation error: %s", message)
            self._record_history(user_input, message)
            return ProducerAgentResult(
                message=message,
                session=self.session,
                tool_error=message,
            )

    def _build_tools(self) -> list[BaseTool]:
        @tool("start_rehearsal")
        def start_rehearsal() -> str:
            """Start rehearsal for all actors in the active runtime session."""
            logger.info("ProducerAgent invoking tool start_rehearsal")
            self.session = self.session_service.start_rehearsal(self.session)
            count = len(self.session.rehearsal_instructions)
            summary = f"Started rehearsal for {count} actor(s)."
            self._tool_events.append(("start_rehearsal", summary))
            return summary

        @tool("run_take")
        def run_take(
            director_instruction: str,
            max_turns: int | None = None,
        ) -> str:
            """Generate a take using an explicit director instruction."""
            logger.info("ProducerAgent invoking tool run_take")
            if not self._has_rehearsal_for_all_actors():
                self._tool_events.append(("run_take", MISSING_REHEARSAL_MESSAGE))
                return MISSING_REHEARSAL_MESSAGE
            self.session = self.session_service.run_take(
                self.session,
                director_instruction=director_instruction,
                max_turns=max_turns,
            )
            turns = (
                self.session.latest_take_result.max_turns
                if self.session.latest_take_result is not None
                else max_turns
            )
            summary = (
                f"Generated a {turns}-turn take with director instruction: "
                f"{director_instruction}."
            )
            self._tool_events.append(("run_take", summary))
            return summary

        return [start_rehearsal, run_take]

    def _session_state_text(self) -> str:
        return "\n".join(
            [
                "Active session state:",
                f"session_id: {self.session.session_id}",
                f"status: {self.session.status}",
                f"actor_count: {len(self.session.actors)}",
                "rehearsal_instruction_count: "
                f"{len(self.session.rehearsal_instructions)}",
                f"has_latest_take: {self.session.latest_take_result is not None}",
            ]
        )

    def _has_rehearsal_for_all_actors(self) -> bool:
        if len(self.session.rehearsal_instructions) != len(self.session.actors):
            return False
        actor_ids = {actor.actor_id for actor in self.session.actors}
        instruction_actor_ids: set[str] = set()
        for instruction in self.session.rehearsal_instructions:
            if not instruction.supporting_sources:
                return False
            instruction_actor_ids.add(instruction.supporting_sources[0].actor_id)
        return instruction_actor_ids == actor_ids

    def _build_agent_app(self) -> Any:
        settings = self._resolve_llm_settings()
        if not settings.model or not self.settings.openrouter_api_key:
            raise RuntimeError("producer agent model unavailable")
        if settings.prompt_path is None:
            raise RuntimeError("producer agent prompt path unavailable")

        from langchain_openai import ChatOpenAI

        chat_kwargs: dict[str, Any] = {
            "model": settings.model,
            "api_key": SecretStr(self.settings.openrouter_api_key),
            "base_url": self.settings.openrouter_base_url,
            "temperature": settings.temperature,
            "max_completion_tokens": settings.max_tokens,
        }
        if settings.reasoning is not None:
            chat_kwargs["reasoning"] = settings.reasoning

        chat = ChatOpenAI(**chat_kwargs)
        system_prompt = settings.prompt_path.read_text(encoding="utf-8")
        return create_agent(
            model=chat,
            tools=self.tools,
            system_prompt=system_prompt,
        )

    def _resolve_llm_settings(self) -> LLMSettings:
        resolved = merge_llm_settings(
            self.settings.producer_agent,
            self._constructor_llm_settings,
        )
        if resolved.prompt_path is not None and not resolved.prompt_path.is_absolute():
            resolved = resolved.model_copy(
                update={
                    "prompt_path": self.settings.project_root / resolved.prompt_path
                }
            )
        return resolved

    def _invoke_tool(self, name: str, args: dict[str, Any]) -> str:
        for tool_item in self.tools:
            if tool_item.name == name:
                return str(tool_item.invoke(args))
        raise ValueError(f"unknown ProducerAgent tool: {name}")

    @staticmethod
    def _extract_messages(output: Any) -> list[BaseMessage]:
        raw_messages = output.get("messages", []) if isinstance(output, dict) else []
        return [
            message
            for message in raw_messages
            if isinstance(message, BaseMessage)
        ]

    @staticmethod
    def _extract_tool_calls(
        messages: list[BaseMessage],
    ) -> list[tuple[str, dict[str, Any]]]:
        tool_calls: list[tuple[str, dict[str, Any]]] = []
        for message in messages:
            if not isinstance(message, AIMessage):
                continue
            for tool_call in getattr(message, "tool_calls", []):
                name = str(tool_call.get("name") or "")
                args = tool_call.get("args") or {}
                if name:
                    tool_calls.append((name, dict(args)))
        return tool_calls

    @staticmethod
    def _final_ai_message(messages: list[BaseMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, AIMessage | ToolMessage):
                return str(message.content)
        return ""

    def _record_history(self, user_input: str, assistant_summary: str) -> None:
        self.chat_history.add_user_message(user_input)
        self.chat_history.add_ai_message(assistant_summary)
