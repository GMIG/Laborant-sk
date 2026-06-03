from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from char_lab.models import CoreSession, Scene


class SessionJsonError(ValueError):
    """Raised when editable session JSON cannot become a CoreSession."""


def session_to_json_text(session: CoreSession) -> str:
    return (
        json.dumps(
            session.model_dump(mode="json"),
            indent=2,
            ensure_ascii=True,
        )
        + "\n"
    )


def apply_session_json(text: str) -> CoreSession:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SessionJsonError(
            f"Session JSON must be valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise SessionJsonError("Session JSON must be a JSON object.")

    try:
        return CoreSession.model_validate(payload).model_copy(deep=True)
    except ValidationError as exc:
        raise SessionJsonError(str(exc)) from exc


def make_draft_session() -> CoreSession:
    return CoreSession(
        session_id="session-viewer-draft",
        status="draft",
        scene=Scene(scene_id="scene", description=""),
        actors=[],
    )


def json_text_from_value(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"
