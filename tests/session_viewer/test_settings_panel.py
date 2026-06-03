from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from char_lab.config import Settings
from char_lab.models import CoreSession, Scene
from char_lab_session_viewer import state
from char_lab_session_viewer.settings_panel import _reload_settings_from_disk


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _write_settings(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "paths": {"corpora_dir": "corpora", "runs_dir": "runs"},
                "provider": {"ollama_base_url": "http://localhost:11434"},
                "llm": {
                    "actor_turn": {
                        "model": "model-from-disk",
                        "prompt_path": "prompts/take_actor_prompt.md",
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_reload_settings_from_disk_does_not_touch_session_state(tmp_path: Path) -> None:
    _write_settings(tmp_path)
    settings = _settings(tmp_path)
    session_state: dict[str, Any] = {}
    state.initialize_viewer_state(session_state, settings, "viewer")
    session_state["viewer:session"] = CoreSession(
        session_id="active-session",
        scene=Scene(scene_id="scene", description=""),
        actors=[],
    )
    session_state["viewer:session_json"] = '{"custom": true}'
    session_state["viewer:session_json_version"] = 5

    _reload_settings_from_disk(session_state, "viewer")

    assert session_state["viewer:session"].session_id == "active-session"
    assert session_state["viewer:session_json"] == '{"custom": true}'
    assert session_state["viewer:session_json_version"] == 5
    assert session_state["viewer:settings"].actor_turn.model == "model-from-disk"
    assert "model-from-disk" in session_state["viewer:settings_json"]
    assert session_state["viewer:settings_json_version"] == 1
