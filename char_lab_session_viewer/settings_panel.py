from __future__ import annotations

import json
from typing import Any

import streamlit as st

from char_lab_session_viewer import state
from char_lab_session_viewer.editor_adapter import json_editor
from char_lab_session_viewer.settings_io import (
    SettingsJsonError,
    load_raw_settings_payload,
    payload_to_settings,
    settings_payload_to_json_text,
    write_settings_payload,
)


def render_settings_panel(session_state: dict[str, Any], namespace: str) -> None:
    settings = state.active_settings(session_state, namespace)
    st.subheader("Settings")
    key_status = "present" if settings.openrouter_api_key else "missing"
    settings_status = str(
        session_state.get(state.namespace_key(namespace, state.SETTINGS_STATUS_KEY), "")
    )
    st.caption(
        f"Project root: {settings.project_root} | "
        f"OpenRouter key: {key_status} | {settings_status}"
    )
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    widget_key = state.editor_widget_key(
        session_state,
        namespace,
        state.SETTINGS_JSON_KEY,
        state.SETTINGS_JSON_VERSION_KEY,
    )
    session_state[editor_key] = json_editor(
        st,
        label="settings.json",
        value=str(session_state.get(editor_key, "{}")),
        key=widget_key,
        height=360,
    )
    col_apply, col_save, col_reload = st.columns(3)
    with col_apply:
        if st.button(
            "Apply settings JSON",
            key=state.namespace_key(namespace, "apply_settings"),
        ):
            _apply_settings(session_state, namespace)
    with col_save:
        if st.button(
            "Save settings.json",
            key=state.namespace_key(namespace, "save_settings"),
        ):
            _save_settings(session_state, namespace)
    with col_reload:
        if st.button(
            "Reload settings from disk",
            key=state.namespace_key(namespace, "reload_settings"),
        ):
            _reload_settings_from_disk(session_state, namespace)


def _apply_settings(session_state: dict[str, Any], namespace: str) -> None:
    settings = state.active_settings(session_state, namespace)
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    try:
        payload = json.loads(str(session_state.get(editor_key, "{}") or "{}"))
        if not isinstance(payload, dict):
            raise SettingsJsonError("settings JSON must be a JSON object")
        applied = payload_to_settings(settings.project_root, payload)
    except (json.JSONDecodeError, SettingsJsonError) as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    session_state[state.namespace_key(namespace, state.SETTINGS_KEY)] = applied
    session_state[state.namespace_key(namespace, state.SETTINGS_STATUS_KEY)] = (
        "settings applied"
    )
    state.set_status(session_state, namespace, "Settings applied.")


def _save_settings(session_state: dict[str, Any], namespace: str) -> None:
    settings = state.active_settings(session_state, namespace)
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    try:
        payload = json.loads(str(session_state.get(editor_key, "{}") or "{}"))
        if not isinstance(payload, dict):
            raise SettingsJsonError("settings JSON must be a JSON object")
        path = write_settings_payload(settings.project_root, payload)
        applied = payload_to_settings(settings.project_root, payload)
    except (json.JSONDecodeError, SettingsJsonError) as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    session_state[state.namespace_key(namespace, state.SETTINGS_KEY)] = applied
    session_state[state.namespace_key(namespace, state.SETTINGS_STATUS_KEY)] = (
        "settings saved"
    )
    state.set_status(session_state, namespace, f"Settings saved to {path}.")


def _reload_settings_from_disk(session_state: dict[str, Any], namespace: str) -> None:
    settings = state.active_settings(session_state, namespace)
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    try:
        raw = load_raw_settings_payload(settings.project_root)
        applied = payload_to_settings(settings.project_root, raw)
    except SettingsJsonError as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    session_state[editor_key] = settings_payload_to_json_text(raw)
    session_state[state.namespace_key(namespace, state.SETTINGS_KEY)] = applied
    session_state[state.namespace_key(namespace, state.SETTINGS_STATUS_KEY)] = (
        "settings reloaded"
    )
    state.bump_editor_version(
        session_state,
        namespace,
        state.SETTINGS_JSON_VERSION_KEY,
    )
    state.set_status(session_state, namespace, "Settings reloaded from disk.")
