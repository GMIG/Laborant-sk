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
from labrat_sk.domain import load_toy_math_domain_runtime  # noqa: E402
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
    st.set_page_config(page_title="Laborant", layout="wide")
    st.markdown(styles_html(), unsafe_allow_html=True)
    session_state = _session_state()
    state.initialize_state(session_state)
    _connect_domain_runtime(session_state)

    st.title("Laborant. Your in-house scientist for domain experimentation.")
    _render_status_row(session_state)
    _render_domain_setup(session_state)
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


def _connect_domain_runtime(session_state: dict[str, Any]) -> None:
    if session_state.get(state.DOMAIN_MANIFEST_KEY):
        return

    try:
        runtime = load_toy_math_domain_runtime()
    except Exception as error:
        message = f"Failed to connect toy_math_domain: {error}"
        session_state[state.DOMAIN_STATUS_KEY] = "error"
        session_state[state.LAST_ERROR_KEY] = message
        state.append_chat_message(
            session_state,
            role="assistant",
            kind="error",
            content=message,
        )
        return

    session_state[state.DOMAIN_MANIFEST_KEY] = runtime.domain_manifest.model_dump(
        mode="json"
    )
    session_state[state.DOMAIN_STATUS_KEY] = "connected"


def _render_domain_setup(session_state: dict[str, Any]) -> None:
    st.subheader("Domain setup")
    manifest = session_state.get(state.DOMAIN_MANIFEST_KEY, {})
    if not isinstance(manifest, dict) or not manifest:
        st.info("Hardwired toy_math_domain is not connected.")
        st.caption("Future: manifest upload and external domain loading.")
        return

    models = manifest.get("models", [])
    functions = manifest.get("functions", [])
    variables = manifest.get("variables", [])

    st.success("Hardwired toy_math_domain connected.")
    columns = st.columns(3)
    with columns[0]:
        st.metric("Models", len(models) if isinstance(models, list) else 0)
    with columns[1]:
        st.metric("Functions", len(functions) if isinstance(functions, list) else 0)
    with columns[2]:
        st.metric("Variables", len(variables) if isinstance(variables, list) else 0)
    with st.expander("Domain manifest", expanded=False):
        st.json(manifest, expanded=False)
    st.caption("TODO: support manifest upload and external domain loading.")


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
    buttonwidth: int = 300
    columns = st.columns(
        len(ACTION_BUTTONS),
        width=len(ACTION_BUTTONS) * (buttonwidth + 10),
    )
    for column, (action, label) in zip(columns, ACTION_BUTTONS, strict=True):
        with column:
            if st.button(label, key=f"labrat_action_{action}", width=buttonwidth):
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
            "Hello. I am your Laborant bot helper."
            "Right now I am in an MVP mode.",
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
