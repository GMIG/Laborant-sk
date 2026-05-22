from __future__ import annotations

from functools import cache
from html import escape
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as st_components

from storylab.rag_lab.corpus_registry import CorpusInfo
from storylab.rag_lab.models import (
    ActorRehearsalInstruction,
    CoreSession,
    ProducerToolEvent,
    RecentDialogueEntry,
)

from char_lab_streamlit import state

STYLE_PATH = Path(__file__).with_name("styles.css")


@cache
def _styles_css() -> str:
    return STYLE_PATH.read_text(encoding="utf-8")


def _styles_html() -> str:
    return f"<style>\n{_styles_css()}\n</style>"


def _inject_styles() -> None:
    st.markdown(_styles_html(), unsafe_allow_html=True)


def render_top_controls(*, locked: bool) -> None:
    left, right = st.columns([4, 1])
    with left:
        status = (
            "Setup is locked for the active runtime session."
            if locked
            else "Settings are editable. Start session to replace runtime state."
        )
        st.caption(status)
    with right:
        st.number_input(
            "Max turns",
            key=state.MAX_TURNS_KEY,
            min_value=1,
            step=1,
            disabled=locked,
        )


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

    st.sidebar.subheader("Session")
    st.sidebar.text_input("Session id", key=state.SESSION_ID_KEY, disabled=disabled)
    st.sidebar.text_input(
        "Rehearsal top k",
        key=state.REHEARSAL_TOP_K_KEY,
        disabled=disabled,
    )

    _actor_fields(
        "Character 1",
        actor_id_key=state.ACTOR_1_ID_KEY,
        name_key=state.ACTOR_1_NAME_KEY,
        based_on_key=state.ACTOR_1_BASED_ON_KEY,
        corpus_key=state.ACTOR_1_CORPUS_KEY,
        provider_key=state.ACTOR_1_PROVIDER_KEY,
        model_key=state.ACTOR_1_MODEL_KEY,
        temperature_key=state.ACTOR_1_TEMPERATURE_KEY,
        max_tokens_key=state.ACTOR_1_MAX_TOKENS_KEY,
        prompt_path_key=state.ACTOR_1_PROMPT_PATH_KEY,
        reasoning_key=state.ACTOR_1_REASONING_KEY,
        corpus_ids=corpus_ids,
        labels=labels,
        disabled=disabled,
    )
    _actor_fields(
        "Character 2",
        actor_id_key=state.ACTOR_2_ID_KEY,
        name_key=state.ACTOR_2_NAME_KEY,
        based_on_key=state.ACTOR_2_BASED_ON_KEY,
        corpus_key=state.ACTOR_2_CORPUS_KEY,
        provider_key=state.ACTOR_2_PROVIDER_KEY,
        model_key=state.ACTOR_2_MODEL_KEY,
        temperature_key=state.ACTOR_2_TEMPERATURE_KEY,
        max_tokens_key=state.ACTOR_2_MAX_TOKENS_KEY,
        prompt_path_key=state.ACTOR_2_PROMPT_PATH_KEY,
        reasoning_key=state.ACTOR_2_REASONING_KEY,
        corpus_ids=corpus_ids,
        labels=labels,
        disabled=disabled,
    )
    _scene_fields(disabled)
    _director_fields(disabled)


def render_saved_session_loader(paths: list[Path]) -> Path | None:
    st.sidebar.subheader("Load saved session")
    if not paths:
        st.sidebar.info("No saved sessions found in runs/sessions.")
        return None

    options = ["", *[str(path) for path in paths]]
    selected = st.sidebar.selectbox(
        "Saved session",
        options=options,
        key=state.SAVED_SESSION_SELECT_KEY,
        format_func=lambda value: (
            "Select a session..." if not value else Path(value).name
        ),
    )
    return Path(selected) if selected else None


def render_loaded_session_summary(summary: dict[str, str]) -> None:
    if not summary:
        return
    with st.sidebar.expander("Loaded source summary", expanded=False):
        _readonly_value("Source", summary.get("source", ""))
        _readonly_value("Saved status", summary.get("status", ""))
        _readonly_value("Created", summary.get("created_at", ""))
        _readonly_value("Updated", summary.get("updated_at", ""))
        _readonly_value(
            "Rehearsal instructions",
            summary.get("rehearsal_instruction_count", "0"),
        )
        _readonly_value(
            "Rehearsal save paths",
            summary.get("rehearsal_save_path_count", "0"),
        )
        _readonly_value("Latest take turns", summary.get("latest_take_turn_count", "0"))
        _readonly_value(
            "Latest director instruction",
            summary.get("latest_director_instruction", ""),
        )


def _readonly_value(label: str, value: str) -> None:
    st.caption(label)
    st.code(value or "None", language=None)


def render_session_info_panel(
    target: Any,
    *,
    active_session: CoreSession | None,
    loaded_session: CoreSession | None,
) -> None:
    with target.container():
        st.subheader("Session")
        session = active_session or loaded_session
        if session is None:
            st.info("Start or load a session to inspect rehearsal state.")
            return
        source_label = "Active runtime" if active_session is not None else "Loaded source"
        _session_info_styles()
        st.html(_session_info_html(session, source_label))


def _session_info_html(session: CoreSession, source_label: str) -> str:
    latest_turn_count = (
        len(session.latest_take_result.recent_dialogue)
        if session.latest_take_result is not None
        else 0
    )
    items = [
        _info_item_html("Source", source_label),
        _info_item_html("Status", session.status),
        _info_item_html("Session id", session.session_id),
        _info_item_html("Scene id", session.scene.scene_id),
        _info_item_html("Actors", str(len(session.actors))),
        _info_item_html("Rehearsal instructions", str(len(session.rehearsal_instructions))),
        _info_item_html("Rehearsal top k", _optional_display(session.rehearsal_top_k)),
        _info_item_html("Latest take turns", str(latest_turn_count)),
        _info_item_html("Created", session.created_at or "None"),
        _info_item_html("Updated", session.updated_at or "None"),
    ]
    return (
        '<div class="char-session-panel">'
        f'<div class="char-session-grid">{"".join(items)}</div>'
        '<div class="char-session-section-title">Rehearsal by actor</div>'
        f"{_rehearsal_actor_summary_html(session)}"
        "</div>"
    )


def _rehearsal_actor_summary_html(session: CoreSession) -> str:
    if not session.actors:
        return '<div class="char-session-muted">No actors configured.</div>'
    instructions_by_actor = _assign_instructions_to_actors(session)
    rows = []
    for actor in session.actors:
        instruction = instructions_by_actor.get(actor.actor_id)
        if instruction is None:
            rows.append(
                '<div class="char-session-actor">'
                f'<div class="char-session-actor-name">{escape(actor.character_name)}</div>'
                '<div class="char-session-muted">No rehearsal instruction.</div>'
                "</div>"
            )
            continue
        sources = ", ".join(
            f"{source.corpus_id}:{source.chunk_id}"
            for source in instruction.supporting_sources
        )
        rows.append(
            '<div class="char-session-actor">'
            f'<div class="char-session-actor-name">{escape(actor.character_name)}</div>'
            f'<div class="char-session-muted">{escape(instruction.instruction_id)}</div>'
            '<div class="char-session-preview">'
            f"{escape(_instruction_preview(instruction.instruction))}"
            "</div>"
            f'<div class="char-session-sources">{escape(sources or "No sources")}</div>'
            "</div>"
        )
    return "".join(rows)


def _assign_instructions_to_actors(
    session: CoreSession,
) -> dict[str, ActorRehearsalInstruction]:
    assignments: dict[str, ActorRehearsalInstruction] = {}
    used_instruction_ids: set[str] = set()

    def assign_unique_match(
        actor_id: str,
        matcher: Any,
    ) -> None:
        if actor_id in assignments:
            return
        matches = [
            instruction
            for instruction in session.rehearsal_instructions
            if instruction.instruction_id not in used_instruction_ids
            and matcher(instruction)
        ]
        if len(matches) != 1:
            return
        instruction = matches[0]
        assignments[actor_id] = instruction
        used_instruction_ids.add(instruction.instruction_id)

    for actor in session.actors:
        assign_unique_match(
            actor.actor_id,
            lambda instruction, actor_id=actor.actor_id: any(
                source.actor_id == actor_id
                for source in instruction.supporting_sources
            ),
        )

    for actor in session.actors:
        assign_unique_match(
            actor.actor_id,
            lambda instruction, corpus_id=actor.source_corpus_id: any(
                source.corpus_id == corpus_id
                for source in instruction.supporting_sources
            ),
        )

    remaining_actors = [
        actor for actor in session.actors if actor.actor_id not in assignments
    ]
    remaining_instructions = [
        instruction
        for instruction in session.rehearsal_instructions
        if instruction.instruction_id not in used_instruction_ids
    ]
    for actor, instruction in zip(remaining_actors, remaining_instructions, strict=False):
        assignments[actor.actor_id] = instruction
        used_instruction_ids.add(instruction.instruction_id)

    return assignments


def _instruction_preview(value: str, limit: int = 220) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 3]}..."


def _optional_display(value: object) -> str:
    return "None" if value is None else str(value)


def _info_item_html(label: str, value: str) -> str:
    return (
        '<div class="char-session-item">'
        f'<div class="char-session-label">{escape(label)}</div>'
        f'<div class="char-session-value">{escape(value)}</div>'
        "</div>"
    )


def _session_info_styles() -> None:
    _inject_styles()


def _session_info_styles_html() -> str:
    return _styles_html()


def _scene_fields(disabled: bool) -> None:
    st.sidebar.subheader("Scene")
    st.sidebar.text_input("Scene id", key=state.SCENE_ID_KEY, disabled=disabled)
    st.sidebar.text_area(
        "Scene description",
        key=state.SCENE_DESCRIPTION_KEY,
        disabled=disabled,
        height=150,
    )
    st.sidebar.text_area(
        "Stage description",
        key=state.SCENE_STAGE_DESCRIPTION_KEY,
        disabled=disabled,
        height=80,
    )
    st.sidebar.text_area(
        "Surroundings",
        key=state.SCENE_SURROUNDINGS_KEY,
        disabled=disabled,
        height=80,
    )
    st.sidebar.text_area(
        "Premise",
        key=state.SCENE_PREMISE_KEY,
        disabled=disabled,
        height=80,
    )
    st.sidebar.text_input(
        "Initial conversation item",
        key=state.SCENE_INITIAL_ITEM_KEY,
        disabled=disabled,
    )
    st.sidebar.text_area(
        "Constraints JSON",
        key=state.SCENE_CONSTRAINTS_KEY,
        disabled=disabled,
        height=90,
    )


def _director_fields(disabled: bool) -> None:
    st.sidebar.subheader("Director")
    director_enabled = st.sidebar.checkbox(
        "Use director config",
        key=state.DIRECTOR_ENABLED_KEY,
        disabled=disabled,
    )
    director_disabled = disabled or not director_enabled
    st.sidebar.text_input(
        "Director id",
        key=state.DIRECTOR_ID_KEY,
        disabled=director_disabled,
    )
    _model_selectbox(
        "Director model",
        state.DIRECTOR_MODEL_KEY,
        disabled=director_disabled,
        allow_blank=True,
    )
    st.sidebar.text_input(
        "Director temperature",
        key=state.DIRECTOR_TEMPERATURE_KEY,
        disabled=director_disabled,
    )


def _actor_fields(
    label: str,
    *,
    actor_id_key: str,
    name_key: str,
    based_on_key: str,
    corpus_key: str,
    provider_key: str,
    model_key: str,
    temperature_key: str,
    max_tokens_key: str,
    prompt_path_key: str,
    reasoning_key: str,
    corpus_ids: list[str],
    labels: dict[str, str],
    disabled: bool,
) -> None:
    st.sidebar.subheader(label)
    st.sidebar.text_input("Actor id", key=actor_id_key, disabled=disabled)
    st.sidebar.text_input("Character name", key=name_key, disabled=disabled)
    st.sidebar.text_input("Based on character", key=based_on_key, disabled=disabled)
    if corpus_ids:
        current_corpus = str(st.session_state.get(corpus_key, ""))
        options = list(corpus_ids)
        if current_corpus and current_corpus not in options:
            options = [current_corpus, *options]
        st.sidebar.selectbox(
            "Corpus",
            options=options,
            key=corpus_key,
            format_func=lambda value: str(
                labels.get(str(value), f"{value} (not registered)")
            ),
            disabled=disabled,
        )
    else:
        st.sidebar.text_input("Corpus", key=corpus_key, disabled=True)
    _provider_selectbox("LLM provider", provider_key, disabled=disabled)
    _model_selectbox("LLM model", model_key, disabled=disabled, allow_blank=True)
    st.sidebar.text_input(
        "Temperature",
        key=temperature_key,
        disabled=disabled,
    )
    st.sidebar.text_input(
        "Max tokens",
        key=max_tokens_key,
        disabled=disabled,
    )
    st.sidebar.text_input(
        "Prompt path",
        key=prompt_path_key,
        disabled=disabled,
    )
    st.sidebar.text_area(
        "Reasoning JSON",
        key=reasoning_key,
        disabled=disabled,
        height=90,
    )


def _model_selectbox(
    label: str,
    key: str,
    *,
    disabled: bool,
    allow_blank: bool = False,
) -> None:
    current_model = str(st.session_state.get(key, ""))
    options = state.model_options_with_current(current_model)
    if allow_blank:
        options = ["", *options]
    st.sidebar.selectbox(
        label,
        options=options,
        key=key,
        disabled=disabled,
        format_func=lambda value: "None" if not value else str(value),
    )


def _provider_selectbox(
    label: str,
    key: str,
    *,
    disabled: bool,
) -> None:
    current_provider = str(st.session_state.get(key, "openrouter") or "openrouter")
    options = state.provider_options_with_current(current_provider)
    st.sidebar.selectbox(
        label,
        options=options,
        key=key,
        disabled=disabled,
    )


def render_dialogue(
    target: Any,
    session: CoreSession | None,
    live_entries: list[RecentDialogueEntry] | None = None,
    *,
    director_instruction: str | None = None,
    max_turns: int | None = None,
) -> None:
    with target.container():
        st.subheader("Dialogue")
        if session is None:
            st.info("Start session to create a runtime session.")
            return

        resolved_entries = _dialogue_entries(session, live_entries or [])
        resolved_director_instruction = (
            director_instruction
            if director_instruction is not None
            else session.latest_director_instruction
        )
        resolved_max_turns = (
            max_turns if max_turns is not None else session.default_max_turns
        )

        _dialogue_styles()
        st.html(
            _dialogue_status_strip_html(
                session,
                resolved_director_instruction,
                resolved_max_turns,
            ),
        )
        st_components.html(
            _scrollable_embed_document(
                _dialogue_body_html(session, resolved_entries),
                scroll_selector=".char-dialogue-scroll",
            ),
            height=460,
            scrolling=False,
        )


def _dialogue_entries(
    session: CoreSession,
    live_entries: list[RecentDialogueEntry],
) -> list[RecentDialogueEntry]:
    if live_entries:
        return live_entries
    if session.latest_take_result is None:
        return []
    return session.latest_take_result.recent_dialogue


def _dialogue_status_strip_html(
    session: CoreSession,
    director_instruction: str,
    max_turns: int | None,
) -> str:
    created_at = session.updated_at or session.created_at or "not created yet"
    max_turns_text = str(max_turns) if max_turns is not None else "Not set"
    return f"""
    <div class="char-dialogue-status-strip">
      {_status_item_html("Created/Updated", created_at)}
      {_status_item_html("Director commentary", director_instruction or "None yet.")}
      {_status_item_html("Scene", session.scene.description or "No scene description.")}
      {_status_item_html("Max turns", max_turns_text)}
    </div>
    """


def _status_item_html(label: str, value: str) -> str:
    return f"""
    <div class="char-dialogue-status-item">
      <div class="char-dialogue-status-label">{escape(label)}</div>
      <div class="char-dialogue-status-value">{escape(value)}</div>
    </div>
    """


def _dialogue_styles_html() -> str:
    return _styles_html()


def _dialogue_styles() -> None:
    _inject_styles()


def _dialogue_body_html(
    session: CoreSession,
    entries: list[RecentDialogueEntry],
) -> str:
    if not entries:
        return (
            '<div class="char-dialogue-scroll">'
            '<div class="char-dialogue-empty">'
            "No take yet. Ask ProducerAgent to start rehearsal, then run a take."
            "</div></div>"
        )

    actor_ids = [actor.actor_id for actor in session.actors]
    turns = []
    for entry in entries:
        side = (
            "right"
            if len(actor_ids) > 1 and entry.actor_id == actor_ids[1]
            else "left"
        )
        turns.append(_turn_bubble_html(entry, side))
    return f'<div class="char-dialogue-scroll">{"".join(turns)}</div>'


def _turn_bubble_html(entry: RecentDialogueEntry, side: str) -> str:
    action_html = (
        f'<div class="char-dialogue-action">{escape(entry.turn.action)}</div>'
        if entry.turn.action
        else ""
    )
    return (
        f'<div class="char-dialogue-row {side}">'
        '<div class="char-dialogue-bubble">'
        '<div class="char-dialogue-meta">'
        f"#{entry.dialogue_number} &middot; {escape(entry.character_name)}"
        "</div>"
        f"{action_html}"
        f'<div class="char-dialogue-line">{escape(entry.turn.line)}</div>'
        "</div></div>"
    )


def render_producer_chat(target: Any, messages: list[dict[str, Any]]) -> None:
    with target.container():
        st.subheader("ProducerAgent")
        if not messages:
            st.info("Ask ProducerAgent to start rehearsal or run a take.")
            return
        st_components.html(
            _scrollable_embed_document(
                _producer_chat_html(messages),
                scroll_selector=".char-producer-window",
            ),
            height=360,
            scrolling=False,
        )


def _producer_chat_html(messages: list[dict[str, Any]]) -> str:
    rendered_messages: list[str] = []
    for message in messages:
        kind = str(message.get("kind", ""))
        if kind == "event":
            event = message.get("event")
            if isinstance(event, ProducerToolEvent):
                rendered_messages.append(_producer_event_html(event))
            continue

        content = ""
        if kind == "user":
            content = str(message.get("content", ""))
        elif kind == "assistant":
            content = str(message.get("content", ""))
        elif kind == "thinking":
            content = str(message.get("content", "Thinking..."))
        if not content:
            continue
        rendered_messages.append(
            '<div class="char-producer-message '
            f'{escape(kind)}">'
            '<div class="char-producer-bubble">'
            f"{escape(content)}"
            "</div></div>"
        )
    return f'<div class="char-producer-window">{"".join(rendered_messages)}</div>'


def _scrollable_embed_document(body_html: str, *, scroll_selector: str) -> str:
    selector_json = json.dumps(scroll_selector)
    return f"""{_styles_html()}
    {body_html}
    <script>
      const scrollSelector = {selector_json};
      const scrollTarget = document.querySelector(scrollSelector);
      if (scrollTarget) {{
        requestAnimationFrame(() => {{
          requestAnimationFrame(() => {{
            scrollTarget.scrollTop = scrollTarget.scrollHeight;
          }});
        }});
      }}
    </script>
"""


def render_tool_event(event: ProducerToolEvent) -> None:
    st.markdown(
        f"""
        <div class="producer-event {event.phase}">
          <strong>{escape(event.phase.title())}</strong>
          &middot; {escape(event.tool_name)} &middot; {escape(event.message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _producer_event_html(event: ProducerToolEvent) -> str:
    return (
        f'<div class="producer-event {escape(event.phase)}">'
        f"<strong>{escape(event.phase.title())}</strong>"
        f" &middot; {escape(event.tool_name)} &middot; {escape(event.message)}"
        "</div>"
    )
