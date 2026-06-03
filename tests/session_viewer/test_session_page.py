from __future__ import annotations

import inspect

from char_lab_session_viewer.session_page import render_session_page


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
