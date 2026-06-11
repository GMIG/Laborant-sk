from __future__ import annotations

from labrat_sk.models import LabratChatMessage, LabratSessionState, WorkflowCommand
from labrat_streamlit import state


def test_initialize_state_creates_labrat_session() -> None:
    session_state: dict[str, object] = {}

    state.initialize_state(session_state)

    session = session_state[state.LABRAT_SESSION_KEY]
    assert isinstance(session, LabratSessionState)
    assert session.session_id
    assert session.chat_messages == [
        LabratChatMessage(
            role="assistant",
            content="Labrat workflow is ready.",
        )
    ]
    assert session_state[state.OPERATION_IN_PROGRESS_KEY] is False
    assert session_state[state.LAST_ERROR_KEY] == ""


def test_initialize_state_preserves_existing_labrat_session() -> None:
    existing = LabratSessionState(session_id="existing")
    session_state: dict[str, object] = {state.LABRAT_SESSION_KEY: existing}

    state.initialize_state(session_state)

    assert session_state[state.LABRAT_SESSION_KEY] is existing


def test_active_labrat_session_repairs_invalid_session_value() -> None:
    session_state: dict[str, object] = {state.LABRAT_SESSION_KEY: "bad"}

    session = state.active_labrat_session(session_state)

    assert isinstance(session, LabratSessionState)
    assert session_state[state.LABRAT_SESSION_KEY] is session


def test_handle_labrat_chat_input_dispatches_workflow(monkeypatch) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)
    captured: list[WorkflowCommand] = []

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
    ) -> LabratSessionState:
        captured.append(command)
        session.chat_messages.append(
            LabratChatMessage(role="assistant", content="Handled chat.")
        )
        return session

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    state.handle_labrat_chat_input(session_state, "Does wording matter?")

    session = state.active_labrat_session(session_state)
    assert captured == [WorkflowCommand(kind="chat", content="Does wording matter?")]
    assert session.chat_messages[-1].content == "Handled chat."


def test_handle_labrat_action_dispatches_known_action(monkeypatch) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)
    captured: list[WorkflowCommand] = []

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
    ) -> LabratSessionState:
        captured.append(command)
        return session

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    state.handle_labrat_action(session_state, "generate_script")

    assert captured == [WorkflowCommand(kind="generate_script")]


def test_handle_labrat_action_rejects_unknown_action() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    try:
        state.handle_labrat_action(session_state, "unknown")
    except ValueError as exc:
        assert str(exc) == "unknown Labrat action: unknown"
    else:
        raise AssertionError("expected ValueError")
