from __future__ import annotations

import asyncio
from pathlib import Path

from storylab.rag_lab.models import ActorConfig, CoreSession, Scene, SessionStatus

from scripts.run_session import (
    start_rehearsal_from_draft,
    start_rehearsal_from_ready,
)


def _run(coro):
    return asyncio.run(coro)


def _session(status: SessionStatus) -> CoreSession:
    return CoreSession(
        session_id="session-room",
        status=status,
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


class FakeSessionService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def create_from_json_file(
        self,
        path: Path | str,
        *,
        phase: SessionStatus,
    ) -> CoreSession:
        self.calls.append(("create_from_json_file", (Path(path), phase)))
        return _session(phase)

    async def start_rehearsal(self, session: CoreSession) -> CoreSession:
        self.calls.append(("start_rehearsal", session.status))
        return session.model_copy(update={"status": "ready"})

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path:
        self.calls.append(
            (
                "save_to_json_file",
                (session.status, Path(path) if path is not None else None),
            )
        )
        return Path(path) if path is not None else Path("default-session.json")


def test_start_rehearsal_from_draft_loads_draft_then_saves_ready_session(
    tmp_path: Path,
) -> None:
    service = FakeSessionService()
    input_path = tmp_path / "draft_session.json"
    output_path = tmp_path / "ready_session.json"

    saved_path = _run(
        start_rehearsal_from_draft(
            input_path,
            output_path,
            service=service,
        )
    )

    assert saved_path == output_path
    assert service.calls == [
        ("create_from_json_file", (input_path, "draft")),
        ("start_rehearsal", "draft"),
        ("save_to_json_file", ("ready", output_path)),
    ]


def test_start_rehearsal_from_ready_loads_ready_then_saves_ready_session(
    tmp_path: Path,
) -> None:
    service = FakeSessionService()
    input_path = tmp_path / "ready_session.json"
    output_path = tmp_path / "refreshed_session.json"

    saved_path = _run(
        start_rehearsal_from_ready(
            input_path,
            output_path,
            service=service,
        )
    )

    assert saved_path == output_path
    assert service.calls == [
        ("create_from_json_file", (input_path, "ready")),
        ("start_rehearsal", "ready"),
        ("save_to_json_file", ("ready", output_path)),
    ]


def test_start_rehearsal_from_draft_uses_default_save_path_when_output_omitted(
    tmp_path: Path,
) -> None:
    service = FakeSessionService()
    input_path = tmp_path / "draft_session.json"

    saved_path = _run(start_rehearsal_from_draft(input_path, service=service))

    assert saved_path == Path("default-session.json")
    assert service.calls == [
        ("create_from_json_file", (input_path, "draft")),
        ("start_rehearsal", "draft"),
        ("save_to_json_file", ("ready", None)),
    ]
