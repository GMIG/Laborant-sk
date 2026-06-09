from __future__ import annotations

from typing import Any

from char_lab.config import Settings
from char_lab.models import CoreSession
from char_lab_session_viewer.commands import PartialRehearsalState
from char_lab_session_viewer.runtime import (
    SessionViewerRuntime,
    build_session_viewer_runtime,
    session_viewer_runtime_signature,
)
from char_lab_session_viewer.session_editor import (
    make_draft_session,
    session_to_json_text,
)
from char_lab_session_viewer.settings_io import (
    load_raw_settings_payload,
    settings_payload_to_json_text,
)


SESSION_KEY = "session"
SESSION_JSON_KEY = "session_json"
SETTINGS_KEY = "settings"
SETTINGS_JSON_KEY = "settings_json"
SESSION_JSON_VERSION_KEY = "session_json_version"
SETTINGS_JSON_VERSION_KEY = "settings_json_version"
PARTIALS_KEY = "partials"
LAST_STATUS_KEY = "last_status"
LAST_ERROR_KEY = "last_error"
DIRECTOR_INSTRUCTION_KEY = "director_instruction"
MAX_TURNS_KEY = "max_turns"
SELECTED_ACTOR_KEY = "selected_actor"
SETTINGS_STATUS_KEY = "settings_status"
RUNTIME_KEY = "runtime"


def namespace_key(namespace: str, key: str) -> str:
    return f"{namespace}:{key}"


def initialize_viewer_state(
    session_state: dict[str, Any],
    settings: Settings,
    namespace: str,
) -> None:
    session = make_draft_session()
    session_state.setdefault(namespace_key(namespace, SESSION_KEY), session)
    session_state.setdefault(
        namespace_key(namespace, SESSION_JSON_KEY),
        session_to_json_text(session),
    )
    session_state.setdefault(namespace_key(namespace, SETTINGS_KEY), settings)
    raw_settings = load_raw_settings_payload(settings.project_root)
    session_state.setdefault(
        namespace_key(namespace, SETTINGS_JSON_KEY),
        settings_payload_to_json_text(raw_settings),
    )
    session_state.setdefault(namespace_key(namespace, SESSION_JSON_VERSION_KEY), 0)
    session_state.setdefault(namespace_key(namespace, SETTINGS_JSON_VERSION_KEY), 0)
    session_state.setdefault(namespace_key(namespace, PARTIALS_KEY), {})
    session_state.setdefault(namespace_key(namespace, LAST_STATUS_KEY), "")
    session_state.setdefault(namespace_key(namespace, LAST_ERROR_KEY), "")
    session_state.setdefault(namespace_key(namespace, DIRECTOR_INSTRUCTION_KEY), "")
    session_state.setdefault(namespace_key(namespace, MAX_TURNS_KEY), 1)
    session_state.setdefault(namespace_key(namespace, SELECTED_ACTOR_KEY), "")
    session_state.setdefault(
        namespace_key(namespace, SETTINGS_STATUS_KEY),
        "settings loaded",
    )


def active_session(session_state: dict[str, Any], namespace: str) -> CoreSession:
    value = session_state[namespace_key(namespace, SESSION_KEY)]
    if not isinstance(value, CoreSession):
        raise TypeError("viewer active session state is not a CoreSession")
    return value


def active_settings(session_state: dict[str, Any], namespace: str) -> Settings:
    value = session_state[namespace_key(namespace, SETTINGS_KEY)]
    if not isinstance(value, Settings):
        raise TypeError("viewer settings state is not Settings")
    return value


def active_runtime(
    session_state: dict[str, Any],
    namespace: str,
    settings: Settings,
) -> SessionViewerRuntime:
    key = namespace_key(namespace, RUNTIME_KEY)
    signature = session_viewer_runtime_signature(settings)
    existing = session_state.get(key)
    if existing is None:
        runtime = build_session_viewer_runtime(settings)
        session_state[key] = runtime
        return runtime
    if not isinstance(existing, SessionViewerRuntime):
        raise TypeError("viewer runtime state is not a SessionViewerRuntime")
    if existing.settings_signature == signature:
        return existing
    existing.close()
    runtime = build_session_viewer_runtime(settings)
    session_state[key] = runtime
    return runtime


def replace_active_session(
    session_state: dict[str, Any],
    namespace: str,
    session: CoreSession,
) -> None:
    copied = session.model_copy(deep=True)
    session_state[namespace_key(namespace, SESSION_KEY)] = copied
    session_state[namespace_key(namespace, SESSION_JSON_KEY)] = session_to_json_text(
        copied
    )
    bump_editor_version(session_state, namespace, SESSION_JSON_VERSION_KEY)


def bump_editor_version(
    session_state: dict[str, Any],
    namespace: str,
    version_key: str,
) -> None:
    key = namespace_key(namespace, version_key)
    current = session_state.get(key, 0)
    session_state[key] = int(current) + 1


def editor_widget_key(
    session_state: dict[str, Any],
    namespace: str,
    editor_key: str,
    version_key: str,
) -> str:
    version = int(session_state.get(namespace_key(namespace, version_key), 0))
    return namespace_key(namespace, f"{editor_key}_widget_{version}")


def actor_partial(
    session_state: dict[str, Any],
    namespace: str,
    actor_id: str,
) -> PartialRehearsalState:
    partials = session_state.setdefault(namespace_key(namespace, PARTIALS_KEY), {})
    if not isinstance(partials, dict):
        raise TypeError("viewer partial rehearsal state is not a dictionary")
    value = partials.setdefault(actor_id, PartialRehearsalState())
    if not isinstance(value, PartialRehearsalState):
        raise TypeError("viewer actor partial state is invalid")
    return value


def set_status(session_state: dict[str, Any], namespace: str, message: str) -> None:
    session_state[namespace_key(namespace, LAST_STATUS_KEY)] = message
    session_state[namespace_key(namespace, LAST_ERROR_KEY)] = ""


def set_error(session_state: dict[str, Any], namespace: str, message: str) -> None:
    session_state[namespace_key(namespace, LAST_ERROR_KEY)] = message
