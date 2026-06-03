from __future__ import annotations

import json

import pytest

from char_lab.models import ActorConfig, CoreSession, LLMSettings, Scene
from char_lab_session_viewer.session_editor import (
    SessionJsonError,
    apply_session_json,
    make_draft_session,
    session_to_json_text,
)


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="draft",
        scene=Scene(scene_id="scene-a", description="A room must be cleared."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
                llm_settings=LLMSettings(model="openai/gpt-4.1-mini"),
            )
        ],
        default_max_turns=4,
        rehearsal_top_k=3,
        rehearsal_evidence_category_count=2,
    )


def test_session_to_json_text_uses_model_json_shape() -> None:
    text = session_to_json_text(_session())

    payload = json.loads(text)
    assert payload["session_id"] == "session-a"
    assert payload["scene"]["scene_id"] == "scene-a"
    assert payload["actors"][0]["llm_settings"]["model"] == "openai/gpt-4.1-mini"
    assert text.endswith("\n")


def test_apply_session_json_validates_core_session() -> None:
    text = session_to_json_text(_session())

    applied = apply_session_json(text)

    assert applied == _session()
    assert applied is not _session()


def test_apply_session_json_rejects_invalid_json() -> None:
    with pytest.raises(SessionJsonError, match="Session JSON must be valid JSON"):
        apply_session_json("{bad json")


def test_apply_session_json_rejects_non_object_json() -> None:
    with pytest.raises(SessionJsonError, match="Session JSON must be a JSON object"):
        apply_session_json("[]")


def test_apply_session_json_reports_model_validation_errors() -> None:
    payload = _session().model_dump(mode="json")
    payload.pop("scene")

    with pytest.raises(SessionJsonError, match="scene"):
        apply_session_json(json.dumps(payload))


def test_make_draft_session_is_minimal_valid_core_session() -> None:
    session = make_draft_session()

    assert session.session_id == "session-viewer-draft"
    assert session.status == "draft"
    assert session.scene.scene_id == "scene"
    assert session.scene.description == ""
    assert session.actors == []
    assert session.rehearsal_results == []
    assert session.latest_take_result is None
