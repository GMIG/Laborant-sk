from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from char_lab.models import CoreSession
from char_lab_session_viewer.session_editor import SessionJsonError, apply_session_json
from char_lab_session_viewer.session_io import SessionFileError, load_session_file


class HandoffError(ValueError):
    """Raised when initial session handoff input is ambiguous or invalid."""


def resolve_initial_session(
    *,
    initial_session: CoreSession | None = None,
    initial_session_json: str | dict[str, Any] | None = None,
    initial_session_path: Path | str | None = None,
) -> CoreSession | None:
    supplied = [
        initial_session is not None,
        initial_session_json is not None,
        initial_session_path is not None,
    ]
    if sum(supplied) > 1:
        raise HandoffError("Only one initial session source may be supplied.")
    if initial_session is not None:
        return initial_session.model_copy(deep=True)
    if initial_session_json is not None:
        text = (
            json.dumps(initial_session_json, ensure_ascii=True)
            if isinstance(initial_session_json, dict)
            else initial_session_json
        )
        try:
            return apply_session_json(text)
        except SessionJsonError as exc:
            raise HandoffError(str(exc)) from exc
    if initial_session_path is not None:
        try:
            return load_session_file(initial_session_path)
        except SessionFileError as exc:
            raise HandoffError(str(exc)) from exc
    return None
