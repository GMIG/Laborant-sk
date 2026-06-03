from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.models import CoreSession, Scene
from char_lab_session_viewer.handoff import HandoffError, resolve_initial_session


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[],
    )


def test_resolve_initial_session_accepts_core_session() -> None:
    session = _session()

    resolved = resolve_initial_session(initial_session=session)

    assert resolved == session
    assert resolved is not session


def test_resolve_initial_session_accepts_json_string() -> None:
    text = json.dumps(_session().model_dump(mode="json"))

    resolved = resolve_initial_session(initial_session_json=text)

    assert resolved is not None
    assert resolved.session_id == "session-a"


def test_resolve_initial_session_accepts_json_object() -> None:
    payload = _session().model_dump(mode="json")

    resolved = resolve_initial_session(initial_session_json=payload)

    assert resolved is not None
    assert resolved.session_id == "session-a"


def test_resolve_initial_session_accepts_file_path(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps(_session().model_dump(mode="json")),
        encoding="utf-8",
    )

    resolved = resolve_initial_session(initial_session_path=path)

    assert resolved is not None
    assert resolved.session_id == "session-a"


def test_resolve_initial_session_rejects_multiple_sources() -> None:
    with pytest.raises(HandoffError, match="Only one initial session source"):
        resolve_initial_session(
            initial_session=_session(),
            initial_session_json={},
        )


def test_resolve_initial_session_returns_none_without_input() -> None:
    assert resolve_initial_session() is None
