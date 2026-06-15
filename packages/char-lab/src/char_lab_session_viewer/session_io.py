from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from char_lab.config import Settings
from char_lab.models import CoreSession
from char_lab.services.session import SessionService


class SessionFileError(ValueError):
    """Raised when a session file cannot be loaded or saved."""


def list_session_files(settings: Settings) -> list[Path]:
    sessions_dir = settings.runs_dir / "sessions"
    if not sessions_dir.exists():
        return []
    return sorted(
        [path for path in sessions_dir.glob("*.json") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SessionFileError(f"session file must be valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise SessionFileError("session file must be a JSON object")
    return payload


def load_session_file(path: Path | str) -> CoreSession:
    session_path = Path(path)
    payload = _load_payload(session_path)
    try:
        migrated = SessionService._migrate_legacy_rehearsal_payload(payload)
        return CoreSession.model_validate(migrated).model_copy(deep=True)
    except (ValidationError, ValueError) as exc:
        raise SessionFileError(str(exc)) from exc


def save_session_file(
    session: CoreSession,
    *,
    settings: Settings | None = None,
    path: Path | str | None = None,
) -> Path:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(session.model_dump(mode="json"), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return output_path

    service = SessionService(settings=settings)
    return service.save_to_json_file(cast(CoreSession, session.model_copy(deep=True)))
