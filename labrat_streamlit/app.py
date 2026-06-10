from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from char_lab.runtime_logging import (  # noqa: E402
    add_log_level_argument,
    configure_runtime_logging,
)
from labrat_streamlit import state  # noqa: E402
from labrat_streamlit.components import (  # noqa: E402
    ACTION_BUTTONS,
    blocking_label_for_action,
    chat_message_markdown,
    styles_html,
    status_items,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    st.set_page_config(page_title="labrat-sk", layout="wide")
    st.markdown(styles_html(), unsafe_allow_html=True)
    session_state = _session_state()
    state.initialize_state(session_state)

    st.title("labrat-sk")
    _render_status_row(session_state)
    _render_domain_setup()
    _render_chat(session_state)
    _handle_chat_input(session_state)
    _render_actions(session_state)


def _render_status_row(session_state: dict[str, Any]) -> None:
    items = status_items(
        domain_status=str(session_state.get(state.DOMAIN_STATUS_KEY, "")),
        script_status=str(session_state.get(state.SCRIPT_STATUS_KEY, "")),
        execution_status=str(session_state.get(state.EXECUTION_STATUS_KEY, "")),
        statistics_status=str(session_state.get(state.STATISTICS_STATUS_KEY, "")),
        report_status=str(session_state.get(state.REPORT_STATUS_KEY, "")),
    )
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        with column:
            st.metric(label, value)


def _render_domain_setup() -> None:
    st.subheader("Domain setup")
    st.info("Hardwired toy_math_domain will be connected in a later stage.")
    st.caption("Future: manifest upload and external domain loading.")


def _render_chat(session_state: dict[str, Any]) -> None:
    st.subheader("Planner chat")
    messages = session_state.get(state.CHAT_MESSAGES_KEY, [])
    if not isinstance(messages, list):
        return
    with st.container(
        height=520,
        border=True,
        key="labrat_chat_window",
        autoscroll=True,
    ):
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "assistant"))
            with st.chat_message(role):
                kind = str(message.get("kind", "text"))
                if kind == "error":
                    st.error(str(message.get("content", "")))
                else:
                    st.markdown(chat_message_markdown(message))


def _render_actions(session_state: dict[str, Any]) -> None:
    st.subheader("Actions")
    columns = st.columns(len(ACTION_BUTTONS))
    for column, (action, label) in zip(columns, ACTION_BUTTONS, strict=True):
        with column:
            if st.button(label, key=f"labrat_action_{action}"):
                _run_workflow_action(
                    blocking_label_for_action(action),
                    lambda action=action: state.handle_shell_action(
                        session_state,
                        action,
                    ),
                )
                st.rerun()


def _handle_chat_input(session_state: dict[str, Any]) -> None:
    with st.container(key="labrat_chat_input_panel"):
        prompt = st.chat_input(
            "Ask the Planner a question, enter a hypothesis, or give an instruction...",
            key="labrat_planner_chat_input",
        )
    if not prompt:
        return
    _run_workflow_action(
        blocking_label_for_action("chat"),
        lambda: state.handle_shell_chat_input(session_state, prompt),
    )
    st.rerun()


def _run_workflow_action(label: str, action: Callable[[], None]) -> None:
    with st.spinner(label):
        action()


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)


if __name__ == "__main__":
    main()
