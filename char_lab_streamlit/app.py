from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any, cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.config import load_settings
from storylab.rag_lab.corpus_registry import CorpusRegistry
from storylab.rag_lab.models import (
    ProducerAgentResult,
    ProducerToolEvent,
    RecentDialogueEntry,
)
from storylab.rag_lab.producer_agent import ProducerAgent
from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
)

from char_lab_streamlit import state
from char_lab_streamlit.components import (
    render_dialogue,
    render_loaded_session_summary,
    render_producer_chat,
    render_saved_session_loader,
    render_session_info_panel,
    render_setup_sidebar,
    render_top_controls,
)


THINKING_MESSAGE_ID = "producer-thinking"


class QueueRuntimeEventSink:
    def __init__(self, event_queue: Queue[dict[str, Any]]) -> None:
        self.event_queue = event_queue

    def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
        self.event_queue.put({"kind": "tool_started", "event": event})

    def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
        self.event_queue.put({"kind": "tool_ended", "event": event})

    def actor_turn(self, entry: RecentDialogueEntry) -> None:
        self.event_queue.put({"kind": "actor_turn", "entry": entry})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    st.set_page_config(page_title="Char Lab", layout="wide")
    settings = load_settings()
    corpus_infos = CorpusRegistry(settings.corpora_dir).list_infos()
    session_state = _session_state()
    state.initialize_state(session_state, settings, corpus_infos)
    _apply_runtime_updates(session_state)

    st.title("Char Lab")
    _render_sidebar(settings, corpus_infos)
    render_top_controls(locked=bool(session_state.get(state.LOCKED_KEY, True)))

    runtime_error = str(session_state.get(state.RUNTIME_ERROR_KEY, ""))
    if runtime_error:
        st.warning(runtime_error)

    work_col, info_col = st.columns([3, 1])
    with work_col:
        dialogue_target = st.empty()
        chat_target = st.empty()
        render_dialogue(
            dialogue_target,
            state.current_session(session_state),
            state.live_dialogue(session_state),
            director_instruction=str(session_state.get(state.PENDING_DIRECTOR_KEY, "")),
            max_turns=int(session_state.get(state.MAX_TURNS_KEY, 0)),
        )
        render_producer_chat(chat_target, session_state.get(state.CHAT_KEY, []))
    with info_col:
        session_info_target = st.empty()
        render_session_info_panel(
            session_info_target,
            active_session=state.current_session(session_state),
            loaded_session=state.current_loaded_session(session_state),
        )

    _handle_chat()
    _poll_runtime_updates()


def _render_sidebar(settings, corpus_infos) -> None:
    session_state = _session_state()
    locked = bool(session_state.get(state.LOCKED_KEY, True))
    pending = bool(session_state.get(state.INVOCATION_PENDING_KEY, False))
    if not locked:
        selected_session_path = render_saved_session_loader(
            state.saved_session_paths(settings)
        )
        if selected_session_path is None:
            if session_state.get(state.LOADED_SESSION_PATH_KEY):
                state.clear_loaded_session(session_state)
        elif str(selected_session_path) != str(
            session_state.get(state.LOADED_SESSION_PATH_KEY, "")
        ):
            try:
                state.load_session_file_into_form(
                    session_state,
                    settings,
                    selected_session_path,
                )
            except Exception as exc:
                session_state[state.RUNTIME_ERROR_KEY] = str(exc)

    render_setup_sidebar(corpus_infos, locked=locked or pending)
    render_loaded_session_summary(
        session_state.get(state.LOADED_SESSION_SUMMARY_KEY, {}),
    )

    if locked:
        if st.sidebar.button("Unlock settings", disabled=pending):
            session_state[state.LOCKED_KEY] = False
            st.rerun()
        return

    if st.sidebar.button(
        "Start session",
        disabled=not corpus_infos or pending,
    ):
        state.start_session(session_state, settings)
        if session_state.get(state.RUNTIME_ERROR_KEY):
            return
        st.rerun()


def _handle_chat() -> None:
    session_state = _session_state()
    locked = bool(session_state.get(state.LOCKED_KEY, True))
    pending = bool(session_state.get(state.INVOCATION_PENDING_KEY, False))
    agent = state.current_agent(session_state)
    disabled = not locked or agent is None or pending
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
    state.append_chat_message(
        session_state,
        {
            "kind": "thinking",
            "id": THINKING_MESSAGE_ID,
            "content": "Thinking...",
        },
    )
    session_state[state.RUNTIME_ERROR_KEY] = ""
    event_queue: Queue[dict[str, Any]] = Queue()
    thread = Thread(
        target=_invoke_agent_worker,
        args=(agent, prompt, event_queue),
        daemon=True,
    )
    session_state[state.INVOCATION_QUEUE_KEY] = event_queue
    session_state[state.INVOCATION_THREAD_KEY] = thread
    session_state[state.INVOCATION_PENDING_KEY] = True
    thread.start()
    st.rerun()


def _invoke_agent_worker(
    agent: ProducerAgent,
    prompt: str,
    event_queue: Queue[dict[str, Any]],
) -> None:
    try:
        result = asyncio.run(
            agent.ainvoke(prompt, event_sink=QueueRuntimeEventSink(event_queue))
        )
    except Exception as exc:  # pragma: no cover - defensive thread boundary
        event_queue.put({"kind": "fatal_error", "message": str(exc)})
        return
    event_queue.put({"kind": "result", "result": result, "agent": agent})


def _apply_runtime_updates(session_state: dict[str, Any]) -> bool:
    event_queue = session_state.get(state.INVOCATION_QUEUE_KEY)
    if not isinstance(event_queue, Queue):
        return False

    updated = False
    while True:
        try:
            item = event_queue.get_nowait()
        except Empty:
            break
        updated = True
        kind = item.get("kind")
        if kind == "tool_started":
            _apply_started_event(session_state, item.get("event"))
        elif kind == "tool_ended":
            _apply_ended_event(session_state, item.get("event"))
        elif kind == "actor_turn":
            _apply_actor_turn(session_state, item.get("entry"))
        elif kind == "result":
            _apply_result(session_state, item)
        elif kind == "fatal_error":
            state.remove_chat_message(session_state, THINKING_MESSAGE_ID)
            session_state[state.RUNTIME_ERROR_KEY] = str(item.get("message", ""))
            _clear_invocation(session_state)
    return updated


def _apply_started_event(
    session_state: dict[str, Any],
    event: Any,
) -> None:
    if not isinstance(event, ProducerToolEvent):
        return
    state.remove_chat_message(session_state, THINKING_MESSAGE_ID)
    if event.tool_name == "run_take":
        session_state[state.LIVE_DIALOGUE_KEY] = []
        director_instruction = event.args.get("director_instruction")
        session_state[state.PENDING_DIRECTOR_KEY] = (
            str(director_instruction) if director_instruction is not None else ""
        )
    state.append_chat_message(session_state, {"kind": "event", "event": event})


def _apply_ended_event(
    session_state: dict[str, Any],
    event: Any,
) -> None:
    if not isinstance(event, ProducerToolEvent):
        return
    state.append_chat_message(session_state, {"kind": "event", "event": event})


def _apply_actor_turn(
    session_state: dict[str, Any],
    entry: Any,
) -> None:
    if not isinstance(entry, RecentDialogueEntry):
        return
    live_entries = session_state.setdefault(state.LIVE_DIALOGUE_KEY, [])
    if isinstance(live_entries, list):
        live_entries.append(entry)


def _apply_result(
    session_state: dict[str, Any],
    item: dict[str, Any],
) -> None:
    result = item.get("result")
    if not isinstance(result, ProducerAgentResult):
        return
    state.remove_chat_message(session_state, THINKING_MESSAGE_ID)
    session_state[state.SESSION_KEY] = result.session
    session_state[state.AGENT_KEY] = item.get("agent")
    session_state[state.RUNTIME_ERROR_KEY] = result.tool_error or ""
    session_state[state.PENDING_DIRECTOR_KEY] = ""
    state.append_chat_message(
        session_state,
        {"kind": "assistant", "content": result.message},
    )
    _clear_invocation(session_state)


def _clear_invocation(session_state: dict[str, Any]) -> None:
    session_state[state.INVOCATION_PENDING_KEY] = False
    session_state[state.INVOCATION_THREAD_KEY] = None
    session_state[state.INVOCATION_QUEUE_KEY] = None


@st.fragment(run_every=0.2)
def _poll_runtime_updates() -> None:
    session_state = _session_state()
    if not bool(session_state.get(state.INVOCATION_PENDING_KEY, False)):
        return
    if _runtime_update_ready(session_state):
        st.rerun()


def _runtime_update_ready(session_state: dict[str, Any]) -> bool:
    event_queue = session_state.get(state.INVOCATION_QUEUE_KEY)
    thread = session_state.get(state.INVOCATION_THREAD_KEY)
    if isinstance(event_queue, Queue) and not event_queue.empty():
        return True
    return isinstance(thread, Thread) and not thread.is_alive()


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)


if __name__ == "__main__":
    main()
