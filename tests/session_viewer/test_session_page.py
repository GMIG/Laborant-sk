from __future__ import annotations

from collections.abc import Awaitable
import inspect
import json
from pathlib import Path
from typing import Any, cast

import pytest
from streamlit.testing.v1 import AppTest

from char_lab.models import CoreSession, Scene
from char_lab_session_viewer import session_page as page_module
from char_lab_session_viewer import state
from char_lab_session_viewer.commands import PartialRehearsalState
from char_lab_session_viewer.session_editor import SessionJsonError
from char_lab_session_viewer.session_page import (
    render_session_page,
    session_download_filename,
    session_from_uploaded_json,
)


def test_render_session_page_exposes_reusable_handoff_parameters() -> None:
    signature = inspect.signature(render_session_page)

    assert list(signature.parameters) == [
        "settings",
        "initial_session",
        "initial_session_json",
        "initial_session_path",
        "state_namespace",
    ]
    assert signature.parameters["state_namespace"].default == "char_lab_session_viewer"


def test_render_session_page_keeps_session_json_controls_visible(
    tmp_path: Path,
) -> None:
    script = f"""
from pathlib import Path

from char_lab.config import Settings
from char_lab_session_viewer.session_page import render_session_page

root = Path({str(tmp_path)!r})
render_session_page(
    settings=Settings(project_root=root, runs_dir=root / "runs"),
    state_namespace="test_viewer",
)
"""
    app = AppTest.from_string(script, default_timeout=10)

    app.run()

    assert not app.exception
    button_labels = {button.label for button in app.button}
    assert "Apply session JSON" in button_labels
    assert "Reset editor from active session" in button_labels
    assert "Session JSON" in {expander.label for expander in app.expander}


class FakeUpload:
    def __init__(self, content: bytes) -> None:
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


class FakeRuntime:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, awaitable: Awaitable[Any]) -> PartialRehearsalState:
        self.calls += 1
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        return PartialRehearsalState(error="from-runtime")


def _session(session_id: str = "session-a") -> CoreSession:
    return CoreSession(
        session_id=session_id,
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[],
    )


def test_run_stage_uses_runtime_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    session_state: dict[str, Any] = {
        state.namespace_key("viewer", state.PARTIALS_KEY): {}
    }
    runtime = FakeRuntime()

    async def make_partial() -> PartialRehearsalState:
        return PartialRehearsalState(error="direct-await")

    monkeypatch.setattr(page_module, "_session_state", lambda: session_state)

    page_module._run_stage(
        "viewer",
        "actor-a",
        cast(Any, runtime),
        make_partial(),
        "Stage completed.",
    )

    assert runtime.calls == 1
    assert session_state["viewer:partials"]["actor-a"].error == "from-runtime"
    assert session_state["viewer:last_status"] == "Stage completed."


def test_session_page_does_not_call_asyncio_run_directly() -> None:
    source = inspect.getsource(page_module)

    assert "asyncio.run" not in source


def test_session_from_uploaded_json_validates_core_session() -> None:
    upload = FakeUpload(json.dumps(_session().model_dump(mode="json")).encode("utf-8"))

    session = session_from_uploaded_json(upload)

    assert session.session_id == "session-a"


def test_session_from_uploaded_json_rejects_non_utf8() -> None:
    upload = FakeUpload(b"\xff")

    with pytest.raises(SessionJsonError, match="UTF-8"):
        session_from_uploaded_json(upload)


def test_session_download_filename_sanitizes_session_id() -> None:
    assert session_download_filename(_session("Room / Take 1")) == "Room_Take_1.json"
