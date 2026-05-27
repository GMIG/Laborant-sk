from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.models import CoreSession, SessionStatus
from storylab.rag_lab.config import load_settings
from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)
from storylab.rag_lab.session_service import SessionService


class SessionServiceLike(Protocol):
    def create_from_json_file(
        self,
        path: Path | str,
        *,
        phase: SessionStatus,
    ) -> CoreSession: ...

    async def start_rehearsal(self, session: CoreSession) -> CoreSession: ...

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path: ...


async def start_rehearsal_from_draft(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    service: SessionServiceLike | None = None,
) -> Path:
    return await _start_rehearsal_from_json(
        input_path,
        output_path,
        phase="draft",
        service=service,
    )


async def start_rehearsal_from_ready(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    service: SessionServiceLike | None = None,
) -> Path:
    return await _start_rehearsal_from_json(
        input_path,
        output_path,
        phase="ready",
        service=service,
    )


async def _start_rehearsal_from_json(
    input_path: Path | str,
    output_path: Path | str | None,
    *,
    phase: SessionStatus,
    service: SessionServiceLike | None = None,
) -> Path:
    session_service = service or SessionService()
    session = session_service.create_from_json_file(input_path, phase=phase)
    rehearsed_session = await session_service.start_rehearsal(session)
    return session_service.save_to_json_file(rehearsed_session, output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StoryLab session functions.")
    parser.add_argument(
        "operation",
        choices=["start_rehearsal_from_draft", "start_rehearsal_from_ready"],
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    add_log_level_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    service = SessionService(settings=settings)
    operations = {
        "start_rehearsal_from_draft": start_rehearsal_from_draft,
        "start_rehearsal_from_ready": start_rehearsal_from_ready,
    }
    output_path = asyncio.run(
        operations[args.operation](args.input, args.output, service=service)
    )
    print(output_path)


if __name__ == "__main__":
    main()
