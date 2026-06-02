from __future__ import annotations

from queue import Queue
from typing import Any, cast

from char_lab_streamlit import app, state
from storylab.rag_lab.models import (
    CoreSession,
    ProducerAgentResult,
    ProducerToolEvent,
    RecentDialogueEntry,
    Scene,
)
from storylab.rag_lab.producer_agent import ProducerAgent


def _result() -> ProducerAgentResult:
    return ProducerAgentResult(
        message="Generated a take.",
        session=CoreSession(
            session_id="session-room",
            scene=Scene(scene_id="room", description="Clear the room."),
            actors=[],
        ),
        tool_name="run_take",
    )


def test_invoke_agent_worker_runs_async_agent_and_queues_result() -> None:
    event_queue: Queue[dict[str, Any]] = Queue()

    class FakeAgent:
        async def ainvoke(self, prompt: str, event_sink=None) -> ProducerAgentResult:
            assert prompt == "run it"
            return _result()

    agent = cast(ProducerAgent, FakeAgent())
    app._invoke_agent_worker(agent, "run it", event_queue)

    item = event_queue.get_nowait()
    assert item["kind"] == "result"
    assert item["result"] == _result()
    assert item["agent"] is agent


def test_apply_started_event_replaces_thinking_and_sets_pending_director() -> None:
    session_state: dict[str, Any] = {
        state.CHAT_KEY: [
            {"kind": "user", "content": "run take"},
            {
                "kind": "thinking",
                "id": app.THINKING_MESSAGE_ID,
                "content": "Thinking...",
            },
        ],
        state.LIVE_DIALOGUE_KEY: ["stale"],
    }
    event = ProducerToolEvent(
        phase="started",
        tool_name="run_take",
        message="Starting take.",
        args={"director_instruction": "Go."},
    )

    app._apply_started_event(session_state, event)

    assert session_state[state.CHAT_KEY] == [
        {"kind": "user", "content": "run take"},
        {"kind": "event", "event": event},
    ]
    assert session_state[state.LIVE_DIALOGUE_KEY] == []
    assert session_state[state.PENDING_DIRECTOR_KEY] == "Go."


def test_apply_ended_event_appends_final_status_without_clearing_pending_director() -> (
    None
):
    session_state: dict[str, Any] = {
        state.CHAT_KEY: [],
        state.PENDING_DIRECTOR_KEY: "Go.",
    }
    event = ProducerToolEvent(
        phase="completed",
        tool_name="run_take",
        message="Generated a take.",
    )

    app._apply_ended_event(session_state, event)

    assert session_state[state.CHAT_KEY] == [{"kind": "event", "event": event}]
    assert session_state[state.PENDING_DIRECTOR_KEY] == "Go."


def test_apply_runtime_updates_processes_queued_result_and_clears_pending() -> None:
    event_queue: Queue[dict[str, Any]] = Queue()
    started_event = ProducerToolEvent(
        phase="started",
        tool_name="run_take",
        message="Starting take.",
        args={"director_instruction": "Go."},
    )
    ended_event = ProducerToolEvent(
        phase="completed",
        tool_name="run_take",
        message="Generated a take.",
    )
    event_queue.put({"kind": "tool_started", "event": started_event})
    event_queue.put({"kind": "tool_ended", "event": ended_event})
    event_queue.put({"kind": "result", "result": _result(), "agent": object()})
    session_state: dict[str, Any] = {
        state.CHAT_KEY: [
            {"kind": "user", "content": "run take"},
            {
                "kind": "thinking",
                "id": app.THINKING_MESSAGE_ID,
                "content": "Thinking...",
            },
        ],
        state.INVOCATION_PENDING_KEY: True,
        state.INVOCATION_QUEUE_KEY: event_queue,
        state.INVOCATION_THREAD_KEY: object(),
    }

    updated = app._apply_runtime_updates(session_state)

    assert updated is True
    assert session_state[state.CHAT_KEY] == [
        {"kind": "user", "content": "run take"},
        {"kind": "event", "event": started_event},
        {"kind": "event", "event": ended_event},
        {"kind": "assistant", "content": "Generated a take."},
    ]
    assert session_state[state.RUNTIME_ERROR_KEY] == ""
    assert session_state[state.PENDING_DIRECTOR_KEY] == ""
    assert session_state[state.INVOCATION_PENDING_KEY] is False
    assert session_state[state.INVOCATION_QUEUE_KEY] is None
    assert session_state[state.INVOCATION_THREAD_KEY] is None


def test_queue_runtime_event_sink_enqueues_actor_turns() -> None:
    event_queue: Queue[dict[str, Any]] = Queue()
    sink = app.QueueRuntimeEventSink(event_queue)
    entry = RecentDialogueEntry.model_validate(
        {
            "dialogue_number": 1,
            "actor_id": "fekla",
            "character_name": "Fekla",
            "turn": {
                "raw_reply": "ACTION: look\nLINE: We keep it.",
                "action": "look",
                "line": "We keep it.",
            },
        }
    )

    sink.actor_turn(entry)

    queued = event_queue.get_nowait()
    assert queued["kind"] == "actor_turn"
    assert queued["entry"] == entry
