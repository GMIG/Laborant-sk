from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab.models import ActorConfig, CoreSession, Scene, SessionStatus
from char_lab_session_viewer.session_io import (
    SessionFileError,
    list_session_files,
    load_session_file,
    save_session_file,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _session(
    session_id: str = "session-a",
    status: SessionStatus = "draft",
) -> CoreSession:
    return CoreSession(
        session_id=session_id,
        status=status,
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            )
        ],
    )


def _write(path: Path, session: CoreSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(session.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )


def test_list_session_files_returns_json_newest_first(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    older = settings.runs_dir / "sessions" / "older.json"
    newer = settings.runs_dir / "sessions" / "newer.json"
    ignored = settings.runs_dir / "sessions" / "ignored.txt"
    _write(older, _session("older"))
    _write(newer, _session("newer"))
    ignored.write_text("ignored", encoding="utf-8")
    older.touch()
    newer.touch()

    assert list_session_files(settings) == [newer, older]


def test_load_session_file_validates_core_session(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    _write(path, _session("loaded"))

    session = load_session_file(path)

    assert session.session_id == "loaded"
    assert session.scene.scene_id == "scene-a"


def test_load_session_file_migrates_legacy_rehearsal_payload(tmp_path: Path) -> None:
    payload = _session("legacy", status="draft").model_dump(mode="json")
    payload.pop("rehearsal_results")
    payload["rehearsal_instructions"] = []
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    session = load_session_file(path)

    assert session.session_id == "legacy"
    assert session.rehearsal_results == []


def test_load_session_file_rejects_non_object_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(SessionFileError, match="session file must be a JSON object"):
        load_session_file(path)


def test_save_session_file_uses_explicit_path(tmp_path: Path) -> None:
    path = tmp_path / "out" / "session.json"
    session = _session("saved")

    saved_path = save_session_file(session, path=path)

    assert saved_path == path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == session.model_dump(mode="json")


def test_save_session_file_uses_service_default_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    session = _session("saved")

    saved_path = save_session_file(session, settings=settings)

    assert saved_path.parent == settings.runs_dir / "sessions"
    assert saved_path.name.endswith("_saved_draft.json")
