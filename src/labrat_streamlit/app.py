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

from lab_core.runtime_logging import (  # noqa: E402
    add_log_level_argument,
    configure_runtime_logging,
)
from labrat_streamlit import state  # noqa: E402
from labrat_streamlit.components import (  # noqa: E402
    ACTION_BUTTONS,
    blocking_label_for_action,
    checker_issue_markdown,
    chat_message_markdown,
    styles_html,
    status_items_for_session,
    tool_event_markdown,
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

    st.title("Laborant. Your in-house scientist for domain experimentation.")
    _render_status_row(session_state)
    _render_domain_setup(session_state)
    _render_workflow_details(session_state)
    _render_chat(session_state)
    _handle_pending_workflow_command(session_state)
    _handle_chat_input(session_state)
    _render_actions(session_state)


def _render_status_row(session_state: dict[str, Any]) -> None:
    session = state.active_labrat_session(session_state)
    items = status_items_for_session(session)
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        with column:
            st.metric(label, value)


def _render_domain_setup(session_state: dict[str, Any]) -> None:
    st.subheader("Domain setup")
    session = state.active_labrat_session(session_state)
    if session.domain_manifest is None:
        st.info("Hardwired domain is not connected.")
        st.caption("The Planner can load the hardwired domain with read_domain.")
        return

    manifest = session.domain_manifest.model_dump(mode="json")
    models = manifest.get("models", [])
    functions = manifest.get("functions", [])
    variables = manifest.get("variables", [])

    st.success("Hardwired domain connected.")
    columns = st.columns(3)
    with columns[0]:
        st.metric("Models", len(models) if isinstance(models, list) else 0)
    with columns[1]:
        st.metric("Functions", len(functions) if isinstance(functions, list) else 0)
    with columns[2]:
        st.metric("Variables", len(variables) if isinstance(variables, list) else 0)
    with st.expander("Domain manifest", expanded=False):
        st.json(manifest, expanded=False)
    # st.caption("TODO: support manifest upload and external domain loading.")


def _render_workflow_details(session_state: dict[str, Any]) -> None:
    session = state.active_labrat_session(session_state)
    if session.visible_tool_events:
        with st.expander("Tool events", expanded=False):
            for event in session.visible_tool_events:
                st.markdown(tool_event_markdown(event))
                if event.payload is not None:
                    st.json(event.payload, expanded=False)
    if session.experiment_design is not None:
        with st.expander("Experiment design", expanded=False):
            st.json(session.experiment_design.model_dump(mode="json"), expanded=False)
    if (
        session.latest_runner_probe is not None
        or session.latest_evaluator_probe is not None
    ):
        with st.expander("Latest probes", expanded=False):
            if session.latest_runner_probe is not None:
                st.json(
                    session.latest_runner_probe.model_dump(mode="json"), expanded=False
                )
            if session.latest_evaluator_probe is not None:
                st.json(
                    session.latest_evaluator_probe.model_dump(mode="json"),
                    expanded=False,
                )
    if session.current_script is not None:
        with st.expander("Current script", expanded=True):
            st.code(session.current_script.script, language="python")
    if session.latest_script_check is not None and session.latest_script_check.issues:
        with st.expander("Checker issues", expanded=True):
            for issue in session.latest_script_check.issues:
                st.markdown(checker_issue_markdown(issue))
    if session.latest_execution_result is not None:
        with st.expander("Execution result", expanded=False):
            st.json(
                session.latest_execution_result.model_dump(mode="json"), expanded=False
            )


def _render_chat(session_state: dict[str, Any]) -> None:
    st.subheader("Planner chat")
    session = state.active_labrat_session(session_state)
    with st.container(
        height=520,
        border=True,
        key="labrat_chat_window",
        autoscroll=True,
    ):
        for message in session.chat_messages:
            role = message.role
            with st.chat_message(role):
                if message.kind == "error":
                    st.error(message.content)
                elif message.kind == "json" and message.payload is not None:
                    st.json(message.payload, expanded=False)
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
                state.handle_labrat_action(
                    session_state,
                    action,
                )
                st.rerun()


def _handle_chat_input(session_state: dict[str, Any]) -> None:
    with st.container(key="labrat_chat_input_panel"):
        prompt = st.chat_input(
            "Type here",
            key="labrat_planner_chat_input",
        )
    if not prompt:
        return
    state.handle_labrat_chat_input(session_state, prompt)
    st.rerun()


def _handle_pending_workflow_command(session_state: dict[str, Any]) -> None:
    command = state.pending_labrat_command(session_state)
    if command is None:
        return
    _run_workflow_action(
        blocking_label_for_action(command.kind),
        lambda: _process_pending_labrat_command(session_state),
    )
    st.rerun()


def _process_pending_labrat_command(session_state: dict[str, Any]) -> None:
    state.process_pending_labrat_command(session_state)


def _run_workflow_action(label: str, action: Callable[[], None]) -> None:
    with st.spinner(label):
        action()


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)


if __name__ == "__main__":
    main()
