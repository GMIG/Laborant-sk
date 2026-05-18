from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

from storylab.rag_lab.corpus_registry import CorpusInfo
from storylab.rag_lab.models import CoreSession, ProducerToolEvent, RecentDialogueEntry

from char_lab_streamlit import state
from char_lab_streamlit.constants import MODEL_OPTIONS


def render_setup_sidebar(
    corpus_infos: list[CorpusInfo],
    *,
    locked: bool,
) -> None:
    corpus_ids = [info.corpus_id for info in corpus_infos]
    labels = {
        info.corpus_id: f"{info.title} ({info.corpus_id})" for info in corpus_infos
    }
    disabled = locked or not corpus_ids

    st.sidebar.header("Setup")
    if not corpus_ids:
        st.sidebar.warning("No registered corpora found.")

    _actor_fields(
        "Character 1",
        name_key=state.ACTOR_1_NAME_KEY,
        based_on_key=state.ACTOR_1_BASED_ON_KEY,
        corpus_key=state.ACTOR_1_CORPUS_KEY,
        model_key=state.ACTOR_1_MODEL_KEY,
        corpus_ids=corpus_ids,
        labels=labels,
        disabled=disabled,
    )
    _actor_fields(
        "Character 2",
        name_key=state.ACTOR_2_NAME_KEY,
        based_on_key=state.ACTOR_2_BASED_ON_KEY,
        corpus_key=state.ACTOR_2_CORPUS_KEY,
        model_key=state.ACTOR_2_MODEL_KEY,
        corpus_ids=corpus_ids,
        labels=labels,
        disabled=disabled,
    )
    st.sidebar.text_area(
        "Scene description",
        key=state.SCENE_DESCRIPTION_KEY,
        disabled=disabled,
        height=150,
    )
    st.sidebar.number_input(
        "Max turns",
        key=state.MAX_TURNS_KEY,
        min_value=1,
        step=1,
        disabled=disabled,
    )


def _actor_fields(
    label: str,
    *,
    name_key: str,
    based_on_key: str,
    corpus_key: str,
    model_key: str,
    corpus_ids: list[str],
    labels: dict[str, str],
    disabled: bool,
) -> None:
    st.sidebar.subheader(label)
    st.sidebar.text_input("Character name", key=name_key, disabled=disabled)
    st.sidebar.text_input("Based on character", key=based_on_key, disabled=disabled)
    if corpus_ids:
        st.sidebar.selectbox(
            "Corpus",
            options=corpus_ids,
            key=corpus_key,
            format_func=lambda value: str(labels.get(str(value), str(value))),
            disabled=disabled,
        )
    else:
        st.sidebar.text_input("Corpus", key=corpus_key, disabled=True)
    st.sidebar.selectbox(
        "LLM model",
        options=list(MODEL_OPTIONS),
        key=model_key,
        disabled=disabled,
    )


def render_dialogue(
    target: Any,
    session: CoreSession | None,
    live_entries: list[RecentDialogueEntry] | None = None,
    *,
    director_instruction: str | None = None,
) -> None:
    with target.container():
        st.subheader("Dialogue")
        if session is None:
            st.info("Lock setup to create a runtime session.")
            return

        resolved_entries = _dialogue_entries(session, live_entries or [])
        resolved_director_instruction = (
            director_instruction
            if director_instruction is not None
            else session.latest_director_instruction
        )
        _dialogue_header(session, resolved_director_instruction)
        _dialogue_styles()
        if not resolved_entries:
            st.info("No take yet. Ask ProducerAgent to start rehearsal, then run a take.")
            return

        actor_ids = [actor.actor_id for actor in session.actors]
        for entry in resolved_entries:
            side = "right" if len(actor_ids) > 1 and entry.actor_id == actor_ids[1] else "left"
            _turn_bubble(entry, side)


def _dialogue_entries(
    session: CoreSession,
    live_entries: list[RecentDialogueEntry],
) -> list[RecentDialogueEntry]:
    if live_entries:
        return live_entries
    if session.latest_take_result is None:
        return []
    return session.latest_take_result.recent_dialogue


def _dialogue_header(session: CoreSession, director_instruction: str) -> None:
    created_at = session.updated_at or session.created_at or "not created yet"
    st.caption(f"Created at: {created_at}")
    st.markdown(f"**Director commentary:** {escape(director_instruction or 'None yet.')}")
    st.markdown(f"**Scene:** {escape(session.scene.description or 'No scene description.')}")


def _dialogue_styles() -> None:
    st.markdown(
        """
        <style>
        .char-dialogue-row { display: flex; margin: 0.45rem 0; }
        .char-dialogue-row.left { justify-content: flex-start; }
        .char-dialogue-row.right { justify-content: flex-end; }
        .char-dialogue-bubble {
            max-width: 72%;
            border: 1px solid #d0d7de;
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
            background: #ffffff;
        }
        .char-dialogue-row.right .char-dialogue-bubble {
            background: #eef5ff;
        }
        .char-dialogue-meta {
            color: #57606a;
            font-size: 0.82rem;
            margin-bottom: 0.25rem;
        }
        .char-dialogue-action {
            color: #57606a;
            font-style: italic;
            margin-bottom: 0.25rem;
        }
        .char-dialogue-line { font-size: 1rem; }
        .producer-event {
            border-radius: 6px;
            padding: 0.35rem 0.55rem;
            margin: 0.25rem 0;
            font-size: 0.9rem;
            border: 1px solid #d0d7de;
        }
        .producer-event.started { background: #fff8c5; }
        .producer-event.completed { background: #dafbe1; }
        .producer-event.error { background: #ffebe9; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _turn_bubble(entry: RecentDialogueEntry, side: str) -> None:
    action_html = (
        f'<div class="char-dialogue-action">{escape(entry.turn.action)}</div>'
        if entry.turn.action
        else ""
    )
    st.markdown(
        f"""
        <div class="char-dialogue-row {side}">
          <div class="char-dialogue-bubble">
            <div class="char-dialogue-meta">
              #{entry.dialogue_number} · {escape(entry.character_name)}
            </div>
            {action_html}
            <div class="char-dialogue-line">{escape(entry.turn.line)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_producer_chat(target: Any, messages: list[dict[str, Any]]) -> None:
    with target.container():
        st.subheader("ProducerAgent")
        if not messages:
            st.info("Ask ProducerAgent to start rehearsal or run a take.")
            return
        _dialogue_styles()
        for message in messages:
            kind = message.get("kind")
            if kind == "user":
                with st.chat_message("user"):
                    st.write(str(message.get("content", "")))
            elif kind == "assistant":
                with st.chat_message("assistant"):
                    st.write(str(message.get("content", "")))
            elif kind == "thinking":
                with st.chat_message("assistant"):
                    st.write(str(message.get("content", "Thinking...")))
            elif kind == "event":
                event = message.get("event")
                if isinstance(event, ProducerToolEvent):
                    render_tool_event(event)


def render_tool_event(event: ProducerToolEvent) -> None:
    st.markdown(
        f"""
        <div class="producer-event {event.phase}">
          <strong>{escape(event.phase.title())}</strong>
          · {escape(event.tool_name)} · {escape(event.message)}
        </div>
        """,
        unsafe_allow_html=True,
    )
