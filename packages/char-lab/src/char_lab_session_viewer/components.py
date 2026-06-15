from __future__ import annotations

from html import escape
import json
from typing import Any

from char_lab.models import CoreSession


def json_display_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n"


def session_status_items(
    session: CoreSession,
    *,
    settings_status: str,
) -> dict[str, str]:
    latest_turn_count = (
        len(session.latest_take_result.recent_dialogue)
        if session.latest_take_result is not None
        else 0
    )
    return {
        "session_id": session.session_id,
        "status": session.status,
        "actor_count": str(len(session.actors)),
        "rehearsal_result_count": str(len(session.rehearsal_results)),
        "latest_take_turn_count": str(latest_turn_count),
        "settings": settings_status,
    }


def dialogue_html(session: CoreSession) -> str:
    entries = (
        session.latest_take_result.recent_dialogue
        if session.latest_take_result is not None
        else []
    )
    if not entries:
        return (
            '<div class="session-viewer-dialogue">'
            '<div class="session-viewer-empty">No take result.</div>'
            "</div>"
        )
    rows: list[str] = []
    for entry in entries:
        action = (
            f'<div class="session-viewer-action">{escape(entry.turn.action)}</div>'
            if entry.turn.action
            else ""
        )
        rows.append(
            '<div class="session-viewer-turn">'
            f'<div class="session-viewer-meta">#{entry.dialogue_number} '
            f"&middot; {escape(entry.character_name)}</div>"
            f"{action}"
            f'<div class="session-viewer-line">{escape(entry.turn.line)}</div>'
            "</div>"
        )
    return f'<div class="session-viewer-dialogue">{"".join(rows)}</div>'
