from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    CoreSession,
    LLMSettings,
    ProducerAgentResult,
    ProducerToolEvent,
    RecentDialogueEntry,
    Scene,
    SourceReference,
    TakeResult,
)
from char_lab.services.producer import ProducerAgent


def _run(coro):
    return asyncio.run(coro)


def _settings(tmp_path) -> Settings:
    prompt_path = tmp_path / "prompts" / "producer_agent_prompt.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("PRODUCER SYSTEM PROMPT", encoding="utf-8")
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        producer_agent=LLMSettings(
            model="producer-model",
            temperature=0,
            max_tokens=200,
            prompt_path=prompt_path,
        ),
    )


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-room",
        scene=Scene(scene_id="room", description="Clear the room."),
        actors=[
            ActorConfig(
                actor_id="fekla",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            )
        ],
    )


def _ready_session() -> CoreSession:
    return _session().model_copy(
        update={"status": "ready", "rehearsal_results": [_result()]}
    )


def _instruction() -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id="instruction-fekla",
        instruction="Use pressure from the room.",
        supporting_sources=[
            SourceReference(
                actor_id="fekla",
                corpus_id="chekhov",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-14T00:00:00+00:00",
    )


def _result() -> ActorRehearsalResult:
    return ActorRehearsalResult(
        actor_id="fekla",
        source_corpus_id="chekhov",
        status="legacy_instruction_only",
        post_read_instruction=_instruction(),
    )


class FakeSessionService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def start_rehearsal(self, session: CoreSession) -> CoreSession:
        self.calls.append(("start_rehearsal", {}))
        return session.model_copy(
            update={"status": "ready", "rehearsal_results": [_result()]}
        )

    async def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> CoreSession:
        self.calls.append(
            (
                "run_take",
                {
                    "director_instruction": director_instruction,
                    "max_turns": max_turns,
                },
            )
        )
        turn = ActorTurn(
            raw_reply="ACTION: touches the trunk\nLINE: We cannot throw that away.",
            action="touches the trunk",
            line="We cannot throw that away.",
        )
        entry = RecentDialogueEntry(
            dialogue_number=1,
            actor_id="fekla",
            character_name="Fekla",
            turn=turn,
        )
        if on_turn is not None:
            on_turn(entry)
        take_result = TakeResult(
            scene_id=session.scene.scene_id,
            max_turns=max_turns or 1,
            recent_dialogue=[entry],
        )
        return session.model_copy(
            update={
                "status": "take_completed",
                "latest_director_instruction": director_instruction,
                "latest_take_result": take_result,
            }
        )

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path:
        resolved_path = Path(path) if path is not None else Path("default-session.json")
        self.calls.append(
            (
                "save_to_json_file",
                {
                    "session_id": session.session_id,
                    "path": Path(path) if path is not None else None,
                },
            )
        )
        return resolved_path


class FakeAgentApp:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.seen_inputs: list[dict[str, Any]] = []
        self.seen_configs: list[object | None] = []

    async def ainvoke(
        self,
        payload: dict[str, Any],
        config: object | None = None,
    ) -> dict[str, Any]:
        self.seen_inputs.append(payload)
        self.seen_configs.append(config)
        return self.response


class RecordingEventSink:
    def __init__(self) -> None:
        self.started_events: list[ProducerToolEvent] = []
        self.ended_events: list[ProducerToolEvent] = []
        self.actor_turns: list[RecentDialogueEntry] = []

    def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
        self.started_events.append(event)

    def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
        self.ended_events.append(event)

    def actor_turn(self, entry: RecentDialogueEntry) -> None:
        self.actor_turns.append(entry)


def test_producer_agent_exposes_runtime_session_tools(tmp_path):
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=FakeAgentApp({"messages": [AIMessage(content="No action.")]}),
    )

    assert agent.tool_names == ["start_rehearsal", "run_take", "save_session"]


def test_producer_agent_serializes_concurrent_invocations(tmp_path):
    class BlockingApp:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0
            self.first_entered = asyncio.Event()
            self.release = asyncio.Event()

        async def ainvoke(self, payload, config=None):
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.first_entered.set()
            await self.release.wait()
            self.active -= 1
            return {"messages": [AIMessage(content="No action.")]}

    async def scenario() -> int:
        app = BlockingApp()
        agent = ProducerAgent(
            session=_session(),
            session_service=FakeSessionService(),
            settings=_settings(tmp_path),
            agent_app=app,
        )
        first = asyncio.create_task(agent.ainvoke("first"))
        await app.first_entered.wait()
        second = asyncio.create_task(agent.ainvoke("second"))
        await asyncio.sleep(0)
        app.release.set()
        await asyncio.gather(first, second)
        return app.peak

    assert asyncio.run(scenario()) == 1


def test_producer_agent_save_session_uses_default_path_when_filename_missing(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_session",
                            "args": {},
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    service = FakeSessionService()
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=service,
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("save this"))

    assert result.tool_name == "save_session"
    assert result.tool_error is None
    assert result.message == "Saved session to default-session.json."
    assert [event.phase for event in result.tool_events] == ["started", "completed"]
    assert result.tool_events[0].message == (
        "Saving session session-room to default path."
    )
    assert result.tool_events[0].args == {"filename": None}
    assert service.calls == [
        (
            "save_to_json_file",
            {"session_id": "session-room", "path": None},
        )
    ]


def test_producer_agent_save_session_resolves_filename_under_runs_sessions(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_session",
                            "args": {"filename": "  scene_take_1  "},
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    service = FakeSessionService()
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=service,
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("save as scene_take_1"))
    expected_path = tmp_path / "runs" / "sessions" / "scene_take_1.json"

    assert result.tool_name == "save_session"
    assert result.tool_error is None
    assert result.message == f"Saved session to {expected_path}."
    assert service.calls == [
        (
            "save_to_json_file",
            {"session_id": "session-room", "path": expected_path},
        )
    ]


def test_producer_agent_save_session_rejects_directory_path_filename(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_session",
                            "args": {"filename": "nested/session"},
                            "id": "call_1",
                        }
                    ],
                )
            ]
        }
    )
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("save as nested/session"))

    assert result.tool_name is None
    assert result.tool_error == "filename must be a file name without directories"
    assert [event.phase for event in result.tool_events] == ["started", "error"]
    assert result.tool_events[1].message == (
        "filename must be a file name without directories"
    )


def test_producer_agent_updates_session_and_stores_control_summary_only(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
                ToolMessage(
                    content=(
                        "Generated a 2-turn take with director instruction: "
                        "make it quieter."
                    ),
                    name="run_take",
                    tool_call_id="call_1",
                ),
                AIMessage(content="Generated a 2-turn take."),
            ]
        }
    )
    service = FakeSessionService()
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=service,
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("run two turns, quieter"))

    assert isinstance(result, ProducerAgentResult)
    assert result.tool_name == "run_take"
    assert result.session.status == "take_completed"
    assert [event.phase for event in result.tool_events] == [
        "started",
        "completed",
    ]
    assert result.tool_events[0].tool_name == "run_take"
    assert result.tool_events[0].message == (
        "Starting take: make it quieter. Turns: 2."
    )
    assert result.tool_events[0].args == {
        "director_instruction": "make it quieter",
        "max_turns": 2,
    }
    assert service.calls == [
        (
            "run_take",
            {
                "director_instruction": "make it quieter",
                "max_turns": 2,
            },
        )
    ]
    history_text = "\n".join(
        str(message.content) for message in agent.chat_history.messages
    )
    assert "run two turns, quieter" in history_text
    assert (
        "Generated a 2-turn take with director instruction: make it quieter."
        in history_text
    )
    assert "We cannot throw that away" not in history_text
    assert isinstance(app.seen_inputs[0]["messages"][0], HumanMessage)


def test_producer_agent_logs_tool_invocation(tmp_path, caplog):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    with caplog.at_level(logging.INFO, logger="char_lab.services.producer"):
        result = _run(agent.ainvoke("run two turns, quieter"))

    assert result.tool_name == "run_take"
    assert "tool.start name=run_take session_id=session-room" in caplog.text
    assert (
        "tool.end name=run_take session_id=session-room outcome=completed"
        in caplog.text
    )
    assert "make it quieter" not in caplog.text


def test_producer_agent_sends_active_session_state_to_model(tmp_path):
    app = FakeAgentApp({"messages": [AIMessage(content="No action.")]})
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    _run(agent.ainvoke("what can we do next?"))

    message_text = "\n".join(
        str(message.content) for message in app.seen_inputs[0]["messages"]
    )
    assert "Active session state:" in message_text
    assert "session_id: session-room" in message_text
    assert "status: draft" in message_text
    assert "actor_count: 1" in message_text
    assert "rehearsal_result_count: 0" in message_text


def test_producer_agent_builds_agent_app_through_dispatcher(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}
    fake_chat = object()

    class FakeBuiltAgentApp:
        async def ainvoke(
            self,
            input_payload: dict[str, object],
            config: object | None = None,
        ) -> dict[str, list[AIMessage]]:
            captured["input_payload"] = input_payload
            captured["config"] = config
            return {"messages": [AIMessage(content="No action.")]}

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> object:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return fake_chat

    def fake_create_agent(
        *,
        model: object,
        tools: list[object],
        system_prompt: str,
    ) -> FakeBuiltAgentApp:
        captured["model"] = model
        captured["tools"] = tools
        captured["system_prompt"] = system_prompt
        return FakeBuiltAgentApp()

    monkeypatch.setattr(
        "char_lab.services.producer.build_chat_model",
        fake_build_chat_model,
    )
    monkeypatch.setattr("char_lab.services.producer.create_agent", fake_create_agent)
    settings = _settings(tmp_path)
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=settings,
    )

    result = _run(agent.ainvoke("what can we do next?"))

    assert result.message == "No action."
    assert captured["settings"] is settings
    assert captured["llm_settings"] == LLMSettings(
        model="producer-model",
        temperature=0,
        max_tokens=200,
        prompt_path=settings.producer_agent.prompt_path,
    )
    assert captured["model"] is fake_chat
    assert captured["system_prompt"] == "PRODUCER SYSTEM PROMPT"
    assert len(captured["tools"]) == 3


def test_producer_agent_passes_safe_model_callback_metadata(tmp_path):
    app = FakeAgentApp({"messages": [AIMessage(content="No action.")]})
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    _run(agent.ainvoke("SECRET USER COMMAND"))

    config = app.seen_configs[0]
    assert isinstance(config, dict)
    assert config["metadata"] == {
        "phase": "producer_agent",
        "session_id": "session-room",
        "provider": "openrouter",
        "model": "producer-model",
    }


def test_producer_agent_blocks_take_when_rehearsal_is_missing(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    service = FakeSessionService()
    agent = ProducerAgent(
        session=_session(),
        session_service=service,
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("run two turns, quieter"))

    assert result.tool_name == "run_take"
    assert result.tool_error is None
    assert result.message == (
        "Cannot run a take before rehearsal instructions exist for every actor. "
        "Start rehearsal first."
    )
    assert [event.phase for event in result.tool_events] == [
        "started",
        "completed",
    ]
    assert result.tool_events[0].message == (
        "Starting take: make it quieter. Turns: 2."
    )
    assert service.calls == []


def test_producer_agent_start_rehearsal_event_uses_safe_session_args(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "start_rehearsal", "args": {}, "id": "call_1"}
                    ],
                ),
            ]
        }
    )
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("start rehearsal"))

    assert result.tool_name == "start_rehearsal"
    assert result.tool_events[0].message == (
        "Starting rehearsal for 1 actor(s) in session session-room."
    )
    assert result.tool_events[0].args == {
        "session_id": "session-room",
        "status": "draft",
        "actor_count": 1,
        "scene_id": "room",
    }


def test_producer_agent_emits_live_started_event_before_service_call(tmp_path):
    class EventAwareSessionService(FakeSessionService):
        def __init__(self, seen_events: list[str]) -> None:
            super().__init__()
            self.seen_events = seen_events

        async def run_take(
            self,
            session: CoreSession,
            director_instruction: str,
            max_turns: int | None = None,
            on_turn: Callable[[RecentDialogueEntry], None] | None = None,
        ) -> CoreSession:
            self.seen_events.append("service_call")
            return await super().run_take(
                session,
                director_instruction=director_instruction,
                max_turns=max_turns,
                on_turn=on_turn,
            )

    class OrderedSink(RecordingEventSink):
        def __init__(self, seen_events: list[str]) -> None:
            super().__init__()
            self.seen_events = seen_events

        def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
            self.seen_events.append(f"started:{event.message}")
            super().producer_tool_started_event(event)

        def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
            self.seen_events.append(f"ended:{event.message}")
            super().producer_tool_ended_event(event)

    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    seen_events: list[str] = []
    service = EventAwareSessionService(seen_events)
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=service,
        settings=_settings(tmp_path),
        agent_app=app,
    )
    sink = OrderedSink(seen_events)

    result = _run(
        agent.ainvoke(
            "run two turns, quieter",
            event_sink=sink,
        )
    )

    assert result.tool_name == "run_take"
    assert [event.message for event in sink.started_events] == [
        "Starting take: make it quieter. Turns: 2."
    ]
    assert seen_events == [
        "started:Starting take: make it quieter. Turns: 2.",
        "service_call",
        "ended:Generated a 2-turn take with director instruction: make it quieter.",
    ]
    assert [event.message for event in sink.ended_events] == [
        "Generated a 2-turn take with director instruction: make it quieter."
    ]


def test_producer_agent_emits_tool_events_to_runtime_event_sink(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "start_rehearsal",
                            "args": {},
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    sink = RecordingEventSink()
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("start rehearsal", event_sink=sink))

    assert result.tool_name == "start_rehearsal"
    assert [event.phase for event in sink.started_events] == ["started"]
    assert [event.phase for event in sink.ended_events] == ["completed"]
    assert sink.started_events[0].message == (
        "Starting rehearsal for 1 actor(s) in session session-room."
    )
    assert sink.started_events + sink.ended_events == result.tool_events


def test_producer_agent_forwards_actor_turns_to_runtime_event_sink(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    sink = RecordingEventSink()
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("run two turns, quieter", event_sink=sink))

    assert result.tool_name == "run_take"
    assert [event.phase for event in sink.started_events] == ["started"]
    assert [event.phase for event in sink.ended_events] == ["completed"]
    assert [entry.dialogue_number for entry in sink.actor_turns] == [1]
    assert sink.actor_turns[0].actor_id == "fekla"
    assert sink.actor_turns[0].character_name == "Fekla"
    assert sink.actor_turns[0].turn.action == "touches the trunk"
    assert sink.actor_turns[0].turn.line == "We cannot throw that away."
    history_text = "\n".join(
        str(message.content) for message in agent.chat_history.messages
    )
    assert "We cannot throw that away" not in history_text


def test_producer_agent_logs_runtime_event_sink_errors_and_continues(
    tmp_path,
    caplog,
):
    class ErrorSink:
        def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
            raise RuntimeError(f"start sink failed: {event.phase}")

        def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
            raise RuntimeError(f"end sink failed: {event.phase}")

        def actor_turn(self, entry: RecentDialogueEntry) -> None:
            raise RuntimeError(f"actor sink failed: {entry.dialogue_number}")

    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it quieter",
                                "max_turns": 2,
                            },
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    with caplog.at_level(logging.WARNING, logger="char_lab.services.producer"):
        result = _run(agent.ainvoke("run two turns, quieter", event_sink=ErrorSink()))

    assert result.tool_name == "run_take"
    assert result.tool_error is None
    assert "ProducerAgent event sink start event error" in caplog.text
    assert "ProducerAgent event sink end event error" in caplog.text
    assert "ProducerAgent event sink actor turn error" in caplog.text


def test_producer_agent_reports_multiple_tool_calls_as_error(tmp_path):
    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "start_rehearsal", "args": {}, "id": "call_1"},
                    ],
                ),
                ToolMessage(
                    content="Started rehearsal for 1 actor.",
                    name="start_rehearsal",
                    tool_call_id="call_1",
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {
                                "director_instruction": "make it smaller",
                                "max_turns": 1,
                            },
                            "id": "call_2",
                        }
                    ],
                ),
                ToolMessage(
                    content=(
                        "Generated a 1-turn take with director instruction: "
                        "make it smaller."
                    ),
                    name="run_take",
                    tool_call_id="call_2",
                ),
            ]
        }
    )
    agent = ProducerAgent(
        session=_session(),
        session_service=FakeSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("do both"))

    assert result.tool_error == "ProducerAgent called more than one tool."
    assert result.tool_name is None


def test_producer_agent_reports_tool_errors_without_storing_actor_dialogue(
    tmp_path,
    caplog,
):
    class ErrorSessionService(FakeSessionService):
        async def run_take(
            self,
            session: CoreSession,
            director_instruction: str,
            max_turns: int | None = None,
            on_turn: Callable[[RecentDialogueEntry], None] | None = None,
        ) -> CoreSession:
            raise ValueError("take failed")

    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_take",
                            "args": {"director_instruction": "try again"},
                            "id": "call_1",
                        }
                    ],
                )
            ]
        }
    )
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=ErrorSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    with caplog.at_level(logging.WARNING, logger="char_lab.services.producer"):
        result = _run(agent.ainvoke("save this"))

    assert result.tool_error == "take failed"
    assert [event.phase for event in result.tool_events] == ["started", "error"]
    assert result.tool_events[1].message == "take failed"
    history_text = "\n".join(
        str(message.content) for message in agent.chat_history.messages
    )
    assert "take failed" in history_text
    assert "ACTION:" not in history_text
    assert (
        "tool.end name=run_take session_id=session-room "
        "outcome=error error=ValueError" in caplog.text
    )
    assert "take failed" not in caplog.text


def test_producer_agent_save_session_reports_errors(tmp_path):
    class ErrorSessionService(FakeSessionService):
        def save_to_json_file(
            self,
            session: CoreSession,
            path: Path | str | None = None,
        ) -> Path:
            raise ValueError("save failed")

    app = FakeAgentApp(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_session",
                            "args": {"filename": "session_backup"},
                            "id": "call_1",
                        }
                    ],
                ),
            ]
        }
    )
    agent = ProducerAgent(
        session=_ready_session(),
        session_service=ErrorSessionService(),
        settings=_settings(tmp_path),
        agent_app=app,
    )

    result = _run(agent.ainvoke("save as session_backup"))

    assert result.tool_name is None
    assert result.tool_error == "save failed"
    assert [event.phase for event in result.tool_events] == ["started", "error"]
    assert result.tool_events[1].message == "save failed"
