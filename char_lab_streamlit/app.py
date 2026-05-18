from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.config import load_settings
from storylab.rag_lab.corpus_registry import CorpusRegistry
from storylab.rag_lab.models import ProducerToolEvent, RecentDialogueEntry

from char_lab_streamlit import state
from char_lab_streamlit.components import (
    render_dialogue,
    render_producer_chat,
    render_setup_sidebar,
)
from char_lab_streamlit.session_builder import validate_setup


class StreamlitRuntimeEventSink:
    def __init__(self, dialogue_target: Any, chat_target: Any) -> None:
        self.dialogue_target = dialogue_target
        self.chat_target = chat_target

    def producer_tool_event(self, event: ProducerToolEvent) -> None:
        session_state = _session_state()
        if event.phase == "started" and event.tool_name == "run_take":
            session_state[state.LIVE_DIALOGUE_KEY] = []
            director_instruction = event.args.get("director_instruction")
            session_state[state.PENDING_DIRECTOR_KEY] = (
                str(director_instruction) if director_instruction is not None else ""
            )
        state.append_chat_message(
            session_state,
            {"kind": "event", "event": event},
        )
        self._rerender()

    def actor_turn(self, entry: RecentDialogueEntry) -> None:
        live_entries = _session_state().setdefault(state.LIVE_DIALOGUE_KEY, [])
        if isinstance(live_entries, list):
            live_entries.append(entry)
        self._rerender_dialogue()

    def _rerender(self) -> None:
        self._rerender_dialogue()
        render_producer_chat(
            self.chat_target,
            _session_state().get(state.CHAT_KEY, []),
        )

    def _rerender_dialogue(self) -> None:
        session_state = _session_state()
        render_dialogue(
            self.dialogue_target,
            state.current_session(session_state),
            state.live_dialogue(session_state),
            director_instruction=str(session_state.get(state.PENDING_DIRECTOR_KEY, "")),
        )


def main() -> None:
    st.set_page_config(page_title="Char Lab", layout="wide")
    settings = load_settings()
    corpus_infos = CorpusRegistry(settings.corpora_dir).list_infos()
    session_state = _session_state()
    state.initialize_state(session_state, settings, corpus_infos)

    st.title("Char Lab")
    _render_sidebar(settings, corpus_infos)

    runtime_error = str(session_state.get(state.RUNTIME_ERROR_KEY, ""))
    if runtime_error:
        st.warning(runtime_error)

    dialogue_target = st.empty()
    chat_target = st.empty()
    render_dialogue(
        dialogue_target,
        state.current_session(session_state),
        state.live_dialogue(session_state),
        director_instruction=str(session_state.get(state.PENDING_DIRECTOR_KEY, "")),
    )
    render_producer_chat(chat_target, session_state.get(state.CHAT_KEY, []))
    _handle_chat(dialogue_target, chat_target)


def _render_sidebar(settings, corpus_infos) -> None:
    session_state = _session_state()
    locked = bool(session_state.get(state.LOCKED_KEY, True))
    render_setup_sidebar(corpus_infos, locked=locked)

    if locked:
        if st.sidebar.button("Unlock setup"):
            session_state[state.LOCKED_KEY] = False
            st.rerun()
        return

    if st.sidebar.button(
        "Lock setup and reset session",
        disabled=not corpus_infos,
    ):
        setup = state.collect_setup(session_state)
        errors = validate_setup(setup)
        if errors:
            session_state[state.RUNTIME_ERROR_KEY] = " ".join(errors)
            return
        try:
            state.reset_runtime(session_state, settings)
        except Exception as exc:
            session_state[state.RUNTIME_ERROR_KEY] = str(exc)
            return
        st.rerun()


def _handle_chat(dialogue_target: Any, chat_target: Any) -> None:
    session_state = _session_state()
    locked = bool(session_state.get(state.LOCKED_KEY, True))
    agent = state.current_agent(session_state)
    disabled = not locked or agent is None
    prompt = st.chat_input(
        "Ask ProducerAgent to start rehearsal or run a take",
        disabled=disabled,
    )
    if not prompt or agent is None:
        return

    state.append_chat_message(
        session_state,
        {"kind": "user", "content": prompt},
    )
    thinking_message_id = "producer-thinking"
    state.append_chat_message(
        session_state,
        {
            "kind": "thinking",
            "id": thinking_message_id,
            "content": "Thinking...",
        },
    )
    render_producer_chat(chat_target, session_state.get(state.CHAT_KEY, []))
    sink = StreamlitRuntimeEventSink(dialogue_target, chat_target)
    result = agent.invoke(prompt, event_sink=sink)
    state.remove_chat_message(session_state, thinking_message_id)
    session_state[state.SESSION_KEY] = result.session
    session_state[state.AGENT_KEY] = agent
    if result.tool_error is not None:
        session_state[state.RUNTIME_ERROR_KEY] = result.tool_error
    else:
        session_state[state.RUNTIME_ERROR_KEY] = ""
    session_state[state.PENDING_DIRECTOR_KEY] = ""
    state.append_chat_message(
        session_state,
        {"kind": "assistant", "content": result.message},
    )
    render_dialogue(
        dialogue_target,
        result.session,
        state.live_dialogue(session_state),
    )
    render_producer_chat(chat_target, session_state.get(state.CHAT_KEY, []))


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)


if __name__ == "__main__":
    main()
