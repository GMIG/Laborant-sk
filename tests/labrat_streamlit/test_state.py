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
    assert session_state[state.PENDING_COMMAND_KEY] is None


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


def test_handle_labrat_chat_input_records_user_message_and_queues_command(
    monkeypatch,
) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
        *,
        record_user_message: bool = True,
    ) -> LabratSessionState:
        raise AssertionError("workflow should not run while queueing chat input")

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    state.handle_labrat_chat_input(session_state, "Does wording matter?")

    session = state.active_labrat_session(session_state)
    assert session.chat_messages[-1] == LabratChatMessage(
        role="user",
        content="Does wording matter?",
    )
    assert session_state[state.PENDING_COMMAND_KEY] == WorkflowCommand(
        kind="chat",
        content="Does wording matter?",
    )


def test_process_pending_labrat_command_dispatches_without_duplicate_user_message(
    monkeypatch,
) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)
    state.handle_labrat_chat_input(session_state, "Does wording matter?")
    captured: list[tuple[WorkflowCommand, bool]] = []

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
        *,
        record_user_message: bool = True,
    ) -> LabratSessionState:
        captured.append((command, record_user_message))
        session.chat_messages.append(
            LabratChatMessage(role="assistant", content="Handled chat.")
        )
        return session

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    processed = state.process_pending_labrat_command(session_state)

    session = state.active_labrat_session(session_state)
    assert processed is True
    assert captured == [
        (WorkflowCommand(kind="chat", content="Does wording matter?"), False)
    ]
    assert [message.role for message in session.chat_messages] == [
        "assistant",
        "user",
        "assistant",
    ]
    assert session.chat_messages[-1].content == "Handled chat."
    assert session_state[state.PENDING_COMMAND_KEY] is None


def test_handle_labrat_action_records_action_and_queues_command(monkeypatch) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
        *,
        record_user_message: bool = True,
    ) -> LabratSessionState:
        raise AssertionError("workflow should not run while queueing action")

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    state.handle_labrat_action(session_state, "generate_script")

    session = state.active_labrat_session(session_state)
    assert session.chat_messages[-1] == LabratChatMessage(
        role="user",
        content="Generate script",
    )
    assert session_state[state.PENDING_COMMAND_KEY] == WorkflowCommand(
        kind="generate_script"
    )


def test_handle_load_domain_action_records_action_and_queues_command(
    monkeypatch,
) -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    def fake_workflow(
        session: LabratSessionState,
        command: WorkflowCommand,
        *,
        record_user_message: bool = True,
    ) -> LabratSessionState:
        raise AssertionError("workflow should not run while queueing action")

    monkeypatch.setattr(state, "run_labrat_workflow", fake_workflow)

    state.handle_labrat_action(session_state, "load_domain")

    session = state.active_labrat_session(session_state)
    assert session.chat_messages[-1] == LabratChatMessage(
        role="user",
        content="Load domain",
    )
    assert session_state[state.PENDING_COMMAND_KEY] == WorkflowCommand(
        kind="load_domain"
    )


def test_handle_labrat_action_rejects_unknown_action() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    try:
        state.handle_labrat_action(session_state, "unknown")
    except ValueError as exc:
        assert str(exc) == "unknown Labrat action: unknown"
    else:
        raise AssertionError("expected ValueError")
