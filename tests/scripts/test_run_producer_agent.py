from __future__ import annotations

import asyncio
from pathlib import Path

from char_lab.models import (
    CoreSession,
    ProducerAgentResult,
    ProducerToolEvent,
    Scene,
)

from scripts.run_producer_agent import DEFAULT_SESSION_PATH, parse_args, run_loop


def _run(coro):
    return asyncio.run(coro)


class FakeAgent:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.session = CoreSession(
            session_id="session-room",
            scene=Scene(scene_id="room", description="Clear the room."),
            actors=[],
        )

    async def ainvoke(
        self,
        user_input: str,
        event_sink=None,
    ) -> ProducerAgentResult:
        self.calls.append(user_input)
        if event_sink is not None:
            event_sink.producer_tool_started_event(
                ProducerToolEvent(
                    phase="started",
                    tool_name="run_take",
                    message="Starting take: try it again. Turns: 1.",
                    args={
                        "director_instruction": "try it again",
                        "max_turns": 1,
                    },
                )
            )
        return ProducerAgentResult(
            message="Generated a take.",
            session=self.session,
            tool_name="run_take",
        )


def test_run_loop_invokes_agent_until_exit_and_prints_tool_summary():
    agent = FakeAgent()
    inputs = iter(["run a take", "exit"])
    output: list[str] = []

    _run(
        run_loop(
            agent,
            input_func=lambda prompt: next(inputs),
            print_func=output.append,
        )
    )

    assert agent.calls == ["run a take"]
    assert output == [
        "Producer: Starting take: try it again. Turns: 1.",
        "Producer: Generated a take.",
        "[tool] run_take",
    ]


def test_parse_args_defaults_session_phase_to_draft_and_warning_logs():
    args = parse_args([])

    assert args.session == DEFAULT_SESSION_PATH
    assert args.phase == "draft"
    assert args.log_level == "WARNING"


def test_default_session_path_points_to_examples_session_seed():
    assert DEFAULT_SESSION_PATH == (
        Path("examples") / "sessions" / "sample_runtime_session.json"
    )


def test_parse_args_accepts_session_phase():
    args = parse_args(["--phase", "ready"])

    assert args.phase == "ready"
