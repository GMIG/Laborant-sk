from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.llm_client import build_chat_openai_kwargs
from storylab.rag_lab.models import (
    CoreSession,
    LLMSettings,
    ProducerAgentResult,
    ProducerToolEvent,
    RecentDialogueEntry,
)
from storylab.rag_lab.runtime_logging import invocation_config


logger = logging.getLogger(__name__)
MISSING_REHEARSAL_MESSAGE = (
    "Cannot run a take before rehearsal instructions exist for every actor. "
    "Start rehearsal first."
)


class RuntimeEventSink(Protocol):
    def producer_tool_started_event(self, event: ProducerToolEvent) -> None: ...

    def producer_tool_ended_event(self, event: ProducerToolEvent) -> None: ...

    def actor_turn(self, entry: RecentDialogueEntry) -> None: ...


class ProducerSessionService(Protocol):
    async def start_rehearsal(self, session: CoreSession) -> CoreSession: ...

    async def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> CoreSession: ...

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path: ...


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
        self._tool_events: list[ProducerToolEvent] = []
        self._event_sink: RuntimeEventSink | None = None
        self._invoke_lock = asyncio.Lock()
        self.tools = self._build_tools()
        self.agent_app = agent_app

    @property
    def tool_names(self) -> list[str]:
        return [tool_item.name for tool_item in self.tools]

    async def ainvoke(
        self,
        user_input: str,
        event_sink: RuntimeEventSink | None = None,
    ) -> ProducerAgentResult:
        async with self._invoke_lock:
            messages = [
                *self.chat_history.messages,
                HumanMessage(content=self._session_state_text()),
                HumanMessage(content=user_input),
            ]
            self._tool_events = []
            self._event_sink = event_sink
            try:
                if self.agent_app is None:
                    self.agent_app = self._build_agent_app()
                llm_settings = self._resolve_llm_settings()
                output = await self.agent_app.ainvoke(
                    {"messages": messages},
                    config=invocation_config(
                        phase="producer_agent",
                        session_id=self.session.session_id,
                        provider="openrouter",
                        model=llm_settings.model or "none",
                    ),
                )
                response_messages = self._extract_messages(output)
                tool_calls = self._extract_tool_calls(response_messages)
                if len(tool_calls) > 1 or len(self._started_tool_events()) > 1:
                    message = "ProducerAgent called more than one tool."
                    self._record_history(user_input, message)
                    return ProducerAgentResult(
                        message=message,
                        session=self.session,
                        tool_error=message,
                        tool_events=list(self._tool_events),
                    )
                if not self._tool_events and tool_calls:
                    tool_name, tool_args = tool_calls[0]
                    await self._invoke_tool(tool_name, tool_args)

                started_events = self._started_tool_events()
                final_event = self._final_tool_event()
                tool_name = started_events[0].tool_name if started_events else None
                message = (
                    final_event.message
                    if final_event is not None
                    else self._final_ai_message(response_messages)
                )
                self._record_history(user_input, message)
                return ProducerAgentResult(
                    message=message,
                    session=self.session,
                    tool_name=tool_name,
                    tool_events=list(self._tool_events),
                )
            except Exception as exc:
                message = str(exc)
                logger.warning("ProducerAgent invocation error: %s", type(exc).__name__)
                self._record_history(user_input, message)
                return ProducerAgentResult(
                    message=message,
                    session=self.session,
                    tool_error=message,
                    tool_events=list(self._tool_events),
                )
            finally:
                self._event_sink = None

    def _build_tools(self) -> list[BaseTool]:
        @tool("start_rehearsal")
        async def start_rehearsal() -> str:
            """Start rehearsal for all actors in the active runtime session."""
            return await self._run_start_rehearsal_tool()

        @tool("run_take")
        async def run_take(
            director_instruction: str,
            max_turns: int | None = None,
        ) -> str:
            """Generate a take using an explicit director instruction."""
            args: dict[str, Any] = {
                "director_instruction": director_instruction,
                "max_turns": max_turns,
            }
            self._emit_started_event(
                ProducerToolEvent(
                    phase="started",
                    tool_name="run_take",
                    message=self._run_take_started_message(
                        director_instruction=director_instruction,
                        max_turns=max_turns,
                    ),
                    args=args,
                )
            )
            if not self._has_rehearsal_for_all_actors():
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="completed",
                        tool_name="run_take",
                        message=MISSING_REHEARSAL_MESSAGE,
                        args=args,
                    )
                )
                return MISSING_REHEARSAL_MESSAGE
            try:
                run_take_args: dict[str, Any] = {
                    "director_instruction": director_instruction,
                    "max_turns": max_turns,
                }
                if self._event_sink is not None:
                    run_take_args["on_turn"] = self._emit_actor_turn
                self.session = await self.session_service.run_take(
                    self.session,
                    **run_take_args,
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
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="completed",
                        tool_name="run_take",
                        message=summary,
                        args=args,
                    )
                )
                return summary
            except Exception as exc:
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="error",
                        tool_name="run_take",
                        message=str(exc),
                        args=args,
                    ),
                    error_type=type(exc).__name__,
                )
                raise

        @tool("save_session")
        def save_session(filename: str | None = None) -> str:
            """Save the active runtime session to a JSON file."""
            normalized_filename = self._normalize_save_filename(filename)
            args: dict[str, Any] = {"filename": normalized_filename}
            self._emit_started_event(
                ProducerToolEvent(
                    phase="started",
                    tool_name="save_session",
                    message=self._save_session_started_message(normalized_filename),
                    args=args,
                )
            )
            try:
                save_path = self._resolve_save_path(normalized_filename)
                saved_path = self.session_service.save_to_json_file(
                    self.session,
                    save_path,
                )
                summary = f"Saved session to {saved_path}."
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="completed",
                        tool_name="save_session",
                        message=summary,
                        args=args,
                    )
                )
                return summary
            except Exception as exc:
                self._emit_ended_event(
                    ProducerToolEvent(
                        phase="error",
                        tool_name="save_session",
                        message=str(exc),
                        args=args,
                    ),
                    error_type=type(exc).__name__,
                )
                raise

        return [start_rehearsal, run_take, save_session]

    async def _run_start_rehearsal_tool(self) -> str:
        args = self._safe_session_args()
        self._emit_started_event(
            ProducerToolEvent(
                phase="started",
                tool_name="start_rehearsal",
                message=(
                    "Starting rehearsal for "
                    f"{args['actor_count']} actor(s) in session "
                    f"{args['session_id']}."
                ),
                args=args,
            )
        )
        try:
            self.session = await self.session_service.start_rehearsal(self.session)
            count = len(self.session.rehearsal_results)
            summary = f"Started rehearsal for {count} actor(s)."
            self._emit_ended_event(
                ProducerToolEvent(
                    phase="completed",
                    tool_name="start_rehearsal",
                    message=summary,
                    args=args,
                )
            )
            return summary
        except Exception as exc:
            self._emit_ended_event(
                ProducerToolEvent(
                    phase="error",
                    tool_name="start_rehearsal",
                    message=str(exc),
                    args=args,
                ),
                error_type=type(exc).__name__,
            )
            raise

    def _emit_started_event(self, event: ProducerToolEvent) -> None:
        self._tool_events.append(event)
        logger.info(
            "tool.start name=%s session_id=%s",
            event.tool_name,
            self.session.session_id,
        )
        if self._event_sink is None:
            return
        try:
            self._event_sink.producer_tool_started_event(event)
        except Exception as exc:
            logger.warning(
                "ProducerAgent event sink start event error: %s",
                type(exc).__name__,
            )

    def _emit_ended_event(
        self,
        event: ProducerToolEvent,
        *,
        error_type: str | None = None,
    ) -> None:
        self._tool_events.append(event)
        if error_type is None:
            logger.info(
                "tool.end name=%s session_id=%s outcome=%s",
                event.tool_name,
                self.session.session_id,
                event.phase,
            )
        else:
            logger.warning(
                "tool.end name=%s session_id=%s outcome=%s error=%s",
                event.tool_name,
                self.session.session_id,
                event.phase,
                error_type,
            )
        if self._event_sink is None:
            return
        try:
            self._event_sink.producer_tool_ended_event(event)
        except Exception as exc:
            logger.warning(
                "ProducerAgent event sink end event error: %s",
                type(exc).__name__,
            )

    def _emit_actor_turn(self, entry: RecentDialogueEntry) -> None:
        if self._event_sink is None:
            return
        try:
            self._event_sink.actor_turn(entry)
        except Exception as exc:
            logger.warning(
                "ProducerAgent event sink actor turn error: %s",
                type(exc).__name__,
            )

    def _started_tool_events(self) -> list[ProducerToolEvent]:
        return [event for event in self._tool_events if event.phase == "started"]

    def _final_tool_event(self) -> ProducerToolEvent | None:
        for event in reversed(self._tool_events):
            if event.phase in {"completed", "error"}:
                return event
        return None

    def _safe_session_args(self) -> dict[str, Any]:
        return {
            "session_id": self.session.session_id,
            "status": self.session.status,
            "actor_count": len(self.session.actors),
            "scene_id": self.session.scene.scene_id,
        }

    @staticmethod
    def _run_take_started_message(
        *,
        director_instruction: str,
        max_turns: int | None,
    ) -> str:
        turns = "default" if max_turns is None else str(max_turns)
        return f"Starting take: {director_instruction}. Turns: {turns}."

    @staticmethod
    def _normalize_save_filename(filename: str | None) -> str | None:
        if filename is None:
            return None
        normalized = filename.strip()
        return normalized or None

    def _resolve_save_path(self, filename: str | None) -> Path | None:
        if filename is None:
            return None
        candidate = Path(filename)
        if (
            candidate.is_absolute()
            or bool(candidate.drive)
            or candidate.name != filename
            or candidate.name in {".", ".."}
        ):
            raise ValueError("filename must be a file name without directories")
        if not candidate.suffix:
            candidate = candidate.with_suffix(".json")
        return self.settings.runs_dir / "sessions" / candidate.name

    def _save_session_started_message(self, filename: str | None) -> str:
        if filename is None:
            return f"Saving session {self.session.session_id} to default path."
        return f"Saving session {self.session.session_id} as {filename}."

    def _session_state_text(self) -> str:
        return "\n".join(
            [
                "Active session state:",
                f"session_id: {self.session.session_id}",
                f"status: {self.session.status}",
                f"actor_count: {len(self.session.actors)}",
                "rehearsal_result_count: "
                f"{len(self.session.rehearsal_results)}",
                f"has_latest_take: {self.session.latest_take_result is not None}",
            ]
        )

    def _has_rehearsal_for_all_actors(self) -> bool:
        if len(self.session.rehearsal_results) != len(self.session.actors):
            return False
        actor_corpora = {
            actor.actor_id: actor.source_corpus_id for actor in self.session.actors
        }
        result_corpora = {
            result.actor_id: result.source_corpus_id
            for result in self.session.rehearsal_results
        }
        return result_corpora == actor_corpora

    def _build_agent_app(self) -> Any:
        settings = self._resolve_llm_settings()
        if not settings.model or not self.settings.openrouter_api_key:
            raise RuntimeError("producer agent model unavailable")
        if settings.prompt_path is None:
            raise RuntimeError("producer agent prompt path unavailable")

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=settings,
            )
        )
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

    async def _invoke_tool(self, name: str, args: dict[str, Any]) -> str:
        for tool_item in self.tools:
            if tool_item.name == name:
                return str(await tool_item.ainvoke(args))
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
