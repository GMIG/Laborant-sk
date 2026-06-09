from __future__ import annotations

from collections.abc import Awaitable
from pathlib import Path
from typing import Any, cast

import pytest

from char_lab.config import Settings
from char_lab.models import CoreSession, Scene
from char_lab_session_viewer.commands import PartialRehearsalState
from char_lab_session_viewer.runtime import (
    SessionViewerRuntime,
    session_viewer_runtime_signature,
)
from char_lab_session_viewer.state import (
    active_runtime,
    active_session,
    actor_partial,
    bump_editor_version,
    editor_widget_key,
    initialize_viewer_state,
    namespace_key,
    replace_active_session,
    set_status,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _session(session_id: str) -> CoreSession:
    return CoreSession(
        session_id=session_id,
        scene=Scene(scene_id="scene", description=""),
        actors=[],
    )


class FakeLoopRunner:
    def __init__(self) -> None:
        self.closed = False

    def run(self, awaitable: Awaitable[Any]) -> None:
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()

    def close(self) -> None:
        self.closed = True


def test_namespace_key_keeps_multiple_pages_separate() -> None:
    assert namespace_key("viewer", "session") == "viewer:session"


def test_initialize_viewer_state_sets_defaults(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)

    initialize_viewer_state(session_state, settings, "viewer")

    assert active_session(session_state, "viewer").session_id == "session-viewer-draft"
    assert session_state["viewer:settings"] == settings
    assert session_state["viewer:last_status"] == ""
    assert session_state["viewer:last_error"] == ""
    assert "session-viewer-draft" in session_state["viewer:session_json"]
    assert session_state["viewer:session_json_version"] == 0
    assert session_state["viewer:settings_json_version"] == 0


def test_active_runtime_reuses_runtime_for_matching_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)
    created: list[SessionViewerRuntime] = []

    def fake_build_runtime(settings: Settings) -> SessionViewerRuntime:
        runtime = SessionViewerRuntime(
            settings_signature=session_viewer_runtime_signature(settings),
            loop_runner=cast(Any, FakeLoopRunner()),
            rehearsal_service=cast(Any, object()),
            take_manager=cast(Any, object()),
        )
        created.append(runtime)
        return runtime

    monkeypatch.setattr(
        "char_lab_session_viewer.state.build_session_viewer_runtime",
        fake_build_runtime,
    )

    first = active_runtime(session_state, "viewer", settings)
    second = active_runtime(session_state, "viewer", settings.model_copy(deep=True))

    assert first is second
    assert created == [first]
    assert session_state["viewer:runtime"] is first


def test_active_runtime_closes_and_replaces_runtime_when_signature_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)
    created: list[SessionViewerRuntime] = []

    def fake_build_runtime(settings: Settings) -> SessionViewerRuntime:
        runtime = SessionViewerRuntime(
            settings_signature=session_viewer_runtime_signature(settings),
            loop_runner=cast(Any, FakeLoopRunner()),
            rehearsal_service=cast(Any, object()),
            take_manager=cast(Any, object()),
        )
        created.append(runtime)
        return runtime

    monkeypatch.setattr(
        "char_lab_session_viewer.state.build_session_viewer_runtime",
        fake_build_runtime,
    )

    first = active_runtime(session_state, "viewer", settings)
    replacement_settings = settings.model_copy(
        update={"ollama_base_url": "http://other-ollama.example:11434"}
    )
    second = active_runtime(session_state, "viewer", replacement_settings)

    assert second is not first
    assert created == [first, second]
    assert cast(FakeLoopRunner, first.loop_runner).closed is True
    assert session_state["viewer:runtime"] is second


def test_replace_active_session_refreshes_json_editor(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")

    replace_active_session(session_state, "viewer", _session("new-session"))

    assert active_session(session_state, "viewer").session_id == "new-session"
    assert '"session_id": "new-session"' in session_state["viewer:session_json"]
    assert session_state["viewer:session_json_version"] == 1


def test_editor_widget_key_uses_separate_versioned_key(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")

    initial_key = editor_widget_key(
        session_state,
        "viewer",
        "session_json",
        "session_json_version",
    )
    bump_editor_version(session_state, "viewer", "session_json_version")
    next_key = editor_widget_key(
        session_state,
        "viewer",
        "session_json",
        "session_json_version",
    )

    assert initial_key == "viewer:session_json_widget_0"
    assert next_key == "viewer:session_json_widget_1"


def test_actor_partial_returns_stable_partial_state(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")

    first = actor_partial(session_state, "viewer", "actor-a")
    first.error = "failed"
    second = actor_partial(session_state, "viewer", "actor-a")

    assert isinstance(first, PartialRehearsalState)
    assert second.error == "failed"


def test_set_status_clears_error_when_status_is_set(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")
    session_state["viewer:last_error"] = "old"

    set_status(session_state, "viewer", "Saved.")

    assert session_state["viewer:last_status"] == "Saved."
    assert session_state["viewer:last_error"] == ""
