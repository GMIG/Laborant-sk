from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.models import (
    ProducerAgentResult,
    ProducerToolEvent,
    RecentDialogueEntry,
    SessionStatus,
)
from storylab.rag_lab.config import load_settings
from storylab.rag_lab.producer_agent import ProducerAgent
from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)
from storylab.rag_lab.session_service import SessionService


DEFAULT_SESSION_PATH = Path("preset") / "sample_runtime_session.json"
EXIT_COMMANDS = {"exit", "quit"}
SESSION_PHASES: tuple[SessionStatus, ...] = ("draft", "ready", "take_completed")


class ProducerAgentLike(Protocol):
    async def ainvoke(
        self,
        user_input: str,
        event_sink: "RuntimeEventSinkLike | None" = None,
    ) -> ProducerAgentResult: ...


class RuntimeEventSinkLike(Protocol):
    def producer_tool_started_event(self, event: ProducerToolEvent) -> None: ...

    def producer_tool_ended_event(self, event: ProducerToolEvent) -> None: ...

    def actor_turn(self, entry: RecentDialogueEntry) -> None: ...


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the StoryLab producer agent.")
    parser.add_argument(
        "--session",
        type=Path,
        default=DEFAULT_SESSION_PATH,
        help="Path to a CoreSession seed JSON file.",
    )
    add_log_level_argument(parser)
    parser.add_argument(
        "--phase",
        choices=SESSION_PHASES,
        default="draft",
        help="Expected status of the session seed JSON file.",
    )
    return parser.parse_args(argv)


async def run_loop(
    agent: ProducerAgentLike,
    *,
    input_func: Callable[[str], str] = input,
    print_func: Callable[[str], None] = print,
) -> None:
    class PrintEventSink:
        def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
            print_func(f"Producer: {event.message}")

        def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
            return None

        def actor_turn(self, entry: RecentDialogueEntry) -> None:
            return None

    sink = PrintEventSink()
    while True:
        try:
            user_input = input_func("> ")
        except EOFError:
            break

        command = user_input.strip()
        if command.lower() in EXIT_COMMANDS:
            break
        if not command:
            continue

        result = await agent.ainvoke(command, event_sink=sink)
        print_func(f"Producer: {result.message}")
        if result.tool_name is not None:
            print_func(f"[tool] {result.tool_name}")
        if result.tool_error is not None:
            print_func(f"[tool_error] {result.tool_error}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    service = SessionService(settings=settings)
    session = service.create_from_json_file(args.session, phase=args.phase)
    agent = ProducerAgent(session=session, session_service=service, settings=settings)
    asyncio.run(run_loop(agent))


if __name__ == "__main__":
    main()
