from __future__ import annotations

from pathlib import Path
import re
from typing import Any, cast

import streamlit as st

from char_lab.config import Settings, load_settings
from char_lab.models import CoreSession
from char_lab_session_viewer import state
from char_lab_session_viewer.commands import (
    actor_by_id,
    commit_actor_rehearsal_result,
    generate_post_read_instruction,
    generate_pre_read_query,
    retrieve_rehearsal_fragments,
    run_full_rehearsal,
    run_take,
)
from char_lab_session_viewer.components import (
    dialogue_html,
    json_display_text,
    session_status_items,
)
from char_lab_session_viewer.editor_adapter import json_editor
from char_lab_session_viewer.handoff import HandoffError, resolve_initial_session
from char_lab_session_viewer.runtime import SessionViewerRuntime
from char_lab_session_viewer.session_editor import (
    SessionJsonError,
    apply_session_json,
    make_draft_session,
    session_to_json_text,
)
from char_lab_session_viewer.session_io import (
    SessionFileError,
    list_session_files,
    load_session_file,
    save_session_file,
)
from char_lab_session_viewer.settings_panel import render_settings_panel


def render_session_page(
    *,
    settings: Settings | None = None,
    initial_session: CoreSession | None = None,
    initial_session_json: str | dict[str, object] | None = None,
    initial_session_path: Path | str | None = None,
    state_namespace: str = "char_lab_session_viewer",
) -> CoreSession | None:
    active_settings = settings or load_settings()
    session_state = _session_state()
    state.initialize_viewer_state(session_state, active_settings, state_namespace)
    _apply_initial_handoff_once(
        state_namespace,
        initial_session=initial_session,
        initial_session_json=initial_session_json,
        initial_session_path=initial_session_path,
    )
    _render_status(state_namespace)
    _render_session_controls(state_namespace)
    left, right = st.columns([2, 1])
    with left:
        _render_runtime_commands(state_namespace)
        _render_dialogue(state_namespace)
        _render_session_editor(state_namespace)
    with right:
        with st.expander("Settings", expanded=False):
            render_settings_panel(_session_state(), state_namespace)
        with st.expander("Rehearsal artifacts", expanded=False):
            _render_artifacts(state_namespace)
    return state.active_session(_session_state(), state_namespace)


def _apply_initial_handoff_once(
    namespace: str,
    *,
    initial_session: CoreSession | None,
    initial_session_json: str | dict[str, object] | None,
    initial_session_path: Path | str | None,
) -> None:
    session_state = _session_state()
    key = state.namespace_key(namespace, "handoff_applied")
    if session_state.get(key):
        return
    try:
        resolved = resolve_initial_session(
            initial_session=initial_session,
            initial_session_json=initial_session_json,
            initial_session_path=initial_session_path,
        )
    except HandoffError as exc:
        state.set_error(session_state, namespace, str(exc))
        session_state[key] = True
        return
    if resolved is not None:
        state.replace_active_session(session_state, namespace, resolved)
    session_state[key] = True


def _render_status(namespace: str) -> None:
    session_state = _session_state()
    session = state.active_session(session_state, namespace)
    settings_status = str(
        session_state.get(state.namespace_key(namespace, state.SETTINGS_STATUS_KEY), "")
    )
    items = session_status_items(session, settings_status=settings_status)
    st.title("Char Lab Session Viewer")
    st.caption(" | ".join(f"{label}: {value}" for label, value in items.items()))
    error = str(
        session_state.get(state.namespace_key(namespace, state.LAST_ERROR_KEY), "")
    )
    status = str(
        session_state.get(state.namespace_key(namespace, state.LAST_STATUS_KEY), "")
    )
    if error:
        st.error(error)
    elif status:
        st.success(status)


def _render_session_controls(namespace: str) -> None:
    session_state = _session_state()
    settings = state.active_settings(session_state, namespace)
    col_new, col_load, col_upload, col_save, col_download = st.columns(5)
    with col_new:
        if st.button(
            "New draft session",
            key=state.namespace_key(namespace, "new_draft"),
        ):
            state.replace_active_session(session_state, namespace, make_draft_session())
            state.set_status(session_state, namespace, "New draft session created.")
    with col_load:
        paths = list_session_files(settings)
        labels = [""] + [str(path) for path in paths]
        selected = st.selectbox(
            "Load from runs/sessions",
            labels,
            key=state.namespace_key(namespace, "load_select"),
            format_func=lambda value: (
                "Select session" if not value else Path(value).name
            ),
        )
        if (
            st.button(
                "Load selected",
                key=state.namespace_key(namespace, "load_selected"),
            )
            and selected
        ):
            _load_path(namespace, selected)
    with col_upload:
        uploaded_file = st.file_uploader(
            "Load session JSON",
            type=["json"],
            key=state.namespace_key(namespace, "load_upload"),
        )
        if (
            # st.button(
            #    "Load uploaded",
            #    key=state.namespace_key(namespace, "load_uploaded_button"),
            # )
            # and
            uploaded_file is not None
        ):
            _load_uploaded_session(namespace, uploaded_file)
    with col_save:
        if st.button(
            "Save to runs/sessions",
            key=state.namespace_key(namespace, "save_default"),
        ):
            session = state.active_session(session_state, namespace)
            path = save_session_file(session, settings=settings)
            state.set_status(session_state, namespace, f"Session saved to {path}.")
    with col_download:
        session = state.active_session(session_state, namespace)
        st.download_button(
            "Download session JSON",
            data=session_to_json_text(session),
            file_name=session_download_filename(session),
            mime="application/json",
            key=state.namespace_key(namespace, "download_session"),
        )


def _load_path(namespace: str, path: Path | str) -> None:
    session_state = _session_state()
    try:
        session = load_session_file(path)
    except SessionFileError as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    state.replace_active_session(session_state, namespace, session)
    state.set_status(session_state, namespace, f"Session loaded from {path}.")


def _load_uploaded_session(namespace: str, uploaded_file: Any) -> None:
    session_state = _session_state()
    try:
        session = session_from_uploaded_json(uploaded_file)
    except SessionJsonError as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    state.replace_active_session(session_state, namespace, session)
    state.set_status(session_state, namespace, "Uploaded session loaded.")


def session_from_uploaded_json(uploaded_file: Any) -> CoreSession:
    try:
        text = uploaded_file.getvalue().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SessionJsonError("Uploaded session JSON must be UTF-8 text.") from exc
    return apply_session_json(text)


def session_download_filename(session: CoreSession) -> str:
    safe_session_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", session.session_id).strip("_")
    return f"{safe_session_id or 'session'}.json"


def _render_session_editor(namespace: str) -> None:
    session_state = _session_state()
    st.subheader("Session JSON")
    editor_key = state.namespace_key(namespace, state.SESSION_JSON_KEY)
    col_apply, col_reset = st.columns(2)
    with col_apply:
        if st.button(
            "Apply session JSON",
            key=state.namespace_key(namespace, "apply_session"),
        ):
            try:
                session = apply_session_json(str(session_state.get(editor_key, "")))
            except SessionJsonError as exc:
                state.set_error(session_state, namespace, str(exc))
                return
            state.replace_active_session(session_state, namespace, session)
            state.set_status(session_state, namespace, "Session JSON applied.")
    with col_reset:
        if st.button(
            "Reset editor from active session",
            key=state.namespace_key(namespace, "reset_session_json"),
        ):
            session = state.active_session(session_state, namespace)
            state.replace_active_session(session_state, namespace, session)
            state.set_status(session_state, namespace, "Session JSON reset.")
    with st.expander("Session JSON", expanded=False):
        widget_key = state.editor_widget_key(
            session_state,
            namespace,
            state.SESSION_JSON_KEY,
            state.SESSION_JSON_VERSION_KEY,
        )
        session_state[editor_key] = json_editor(
            st,
            label="CoreSession JSON",
            value=str(session_state.get(editor_key, "")),
            key=widget_key,
            height=620,
        )


def _render_runtime_commands(namespace: str) -> None:
    session_state = _session_state()
    st.subheader("Runtime commands")
    session = state.active_session(session_state, namespace)
    settings = state.active_settings(session_state, namespace)
    if st.button(
        "Run full rehearsal",
        key=state.namespace_key(namespace, "full_rehearsal"),
    ):
        try:
            runtime = state.active_runtime(session_state, namespace, settings)
            updated = runtime.run(
                run_full_rehearsal(
                    session,
                    settings,
                    rehearsal_service=runtime.rehearsal_service,
                    take_manager=runtime.take_manager,
                )
            )
        except Exception as exc:
            state.set_error(session_state, namespace, str(exc))
            return
        state.replace_active_session(session_state, namespace, updated)
        state.set_status(session_state, namespace, "Full rehearsal completed.")

    actor_ids = [actor.actor_id for actor in session.actors]
    selected = (
        st.selectbox(
            "Actor",
            actor_ids,
            key=state.namespace_key(namespace, state.SELECTED_ACTOR_KEY),
        )
        if actor_ids
        else ""
    )
    if selected:
        _render_stage_buttons(namespace, selected)

    st.text_area(
        "Director instruction",
        key=state.namespace_key(namespace, state.DIRECTOR_INSTRUCTION_KEY),
        height=90,
    )
    st.number_input(
        "Max turns",
        min_value=1,
        step=1,
        key=state.namespace_key(namespace, state.MAX_TURNS_KEY),
    )
    if st.button("Run take", key=state.namespace_key(namespace, "run_take")):
        try:
            runtime = state.active_runtime(session_state, namespace, settings)
            updated = runtime.run(
                run_take(
                    session,
                    settings,
                    director_instruction=str(
                        session_state.get(
                            state.namespace_key(
                                namespace,
                                state.DIRECTOR_INSTRUCTION_KEY,
                            ),
                            "",
                        )
                    ),
                    max_turns=int(
                        session_state.get(
                            state.namespace_key(namespace, state.MAX_TURNS_KEY),
                            session.default_max_turns or 1,
                        )
                    ),
                    rehearsal_service=runtime.rehearsal_service,
                    take_manager=runtime.take_manager,
                )
            )
        except Exception as exc:
            state.set_error(session_state, namespace, str(exc))
            return
        state.replace_active_session(session_state, namespace, updated)
        state.set_status(session_state, namespace, "Take completed.")


def _render_stage_buttons(namespace: str, actor_id: str) -> None:
    session_state = _session_state()
    session = state.active_session(session_state, namespace)
    settings = state.active_settings(session_state, namespace)
    actor = actor_by_id(session, actor_id)
    partial = state.actor_partial(session_state, namespace, actor_id)
    col_pre, col_retrieve, col_post, col_commit = st.columns(4)
    with col_pre:
        if st.button(
            "Generate pre-read query",
            key=state.namespace_key(namespace, f"pre_{actor_id}"),
        ):
            runtime = state.active_runtime(session_state, namespace, settings)
            _run_stage(
                namespace,
                actor_id,
                runtime,
                generate_pre_read_query(
                    runtime.rehearsal_service,
                    session,
                    actor,
                    partial,
                ),
                "Pre-read query generated.",
            )
    with col_retrieve:
        if st.button(
            "Retrieve rehearsal fragments",
            key=state.namespace_key(namespace, f"retrieve_{actor_id}"),
        ):
            runtime = state.active_runtime(session_state, namespace, settings)
            _run_stage(
                namespace,
                actor_id,
                runtime,
                retrieve_rehearsal_fragments(
                    runtime.rehearsal_service,
                    actor,
                    partial,
                    top_k=session.rehearsal_top_k,
                ),
                "Fragments retrieved.",
            )
    with col_post:
        if st.button(
            "Generate post-read instruction",
            key=state.namespace_key(namespace, f"post_{actor_id}"),
        ):
            runtime = state.active_runtime(session_state, namespace, settings)
            _run_stage(
                namespace,
                actor_id,
                runtime,
                generate_post_read_instruction(
                    runtime.rehearsal_service,
                    session,
                    actor,
                    partial,
                ),
                "Post-read instruction generated.",
            )
    with col_commit:
        if st.button(
            "Commit actor rehearsal result",
            key=state.namespace_key(namespace, f"commit_{actor_id}"),
        ):
            try:
                updated = commit_actor_rehearsal_result(session, actor_id, partial)
            except Exception as exc:
                state.set_error(session_state, namespace, str(exc))
                return
            state.replace_active_session(session_state, namespace, updated)
            state.set_status(
                session_state,
                namespace,
                "Actor rehearsal result committed.",
            )


def _run_stage(
    namespace: str,
    actor_id: str,
    runtime: SessionViewerRuntime,
    awaitable: Any,
    message: str,
) -> None:
    session_state = _session_state()
    try:
        partial = runtime.run(awaitable)
    except Exception as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    partials = session_state[state.namespace_key(namespace, state.PARTIALS_KEY)]
    partials[actor_id] = partial
    state.set_status(session_state, namespace, message)


def _render_artifacts(namespace: str) -> None:
    session_state = _session_state()
    st.subheader("Rehearsal artifacts")
    session = state.active_session(session_state, namespace)
    selected = str(
        session_state.get(state.namespace_key(namespace, state.SELECTED_ACTOR_KEY), "")
    )
    if selected:
        partial = state.actor_partial(session_state, namespace, selected)
        st.caption("Partial stage artifacts")
        st.code(
            json_display_text(
                {
                    "pre_read_query": partial.pre_read_query.model_dump(mode="json")
                    if partial.pre_read_query is not None
                    else None,
                    "retrieved_chunks": [
                        chunk.model_dump(mode="json")
                        for chunk in partial.retrieved_chunks
                    ],
                    "post_read_instruction": partial.post_read_instruction.model_dump(
                        mode="json"
                    )
                    if partial.post_read_instruction is not None
                    else None,
                }
            ),
            language="json",
        )
    st.caption("Committed rehearsal results")
    st.code(
        json_display_text(
            [result.model_dump(mode="json") for result in session.rehearsal_results]
        ),
        language="json",
    )


def _render_dialogue(namespace: str) -> None:
    st.subheader("Dialogue")
    st.markdown(
        dialogue_html(state.active_session(_session_state(), namespace)),
        unsafe_allow_html=True,
    )


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)
