from __future__ import annotations

from labrat_streamlit import state


def test_initialize_state_sets_shell_defaults() -> None:
    session_state: dict[str, object] = {}

    state.initialize_state(session_state)

    assert session_state[state.CHAT_MESSAGES_KEY] == [
        {
            "role": "assistant",
            "kind": "text",
            "content": "Labrat shell is ready. Backend is not connected yet.",
        }
    ]
    assert session_state[state.DOMAIN_STATUS_KEY] == "not connected"
    assert session_state[state.SCRIPT_STATUS_KEY] == "none"
    assert session_state[state.EXECUTION_STATUS_KEY] == "not run"
    assert session_state[state.STATISTICS_STATUS_KEY] == "not calculated"
    assert session_state[state.REPORT_STATUS_KEY] == "not generated"
    assert session_state[state.DOMAIN_MANIFEST_KEY] == {}
    assert session_state[state.OPERATION_IN_PROGRESS_KEY] is False
    assert session_state[state.LAST_ERROR_KEY] == ""


def test_initialize_state_preserves_existing_chat_messages() -> None:
    session_state: dict[str, object] = {
        state.CHAT_MESSAGES_KEY: [
            {"role": "user", "kind": "text", "content": "existing"}
        ]
    }

    state.initialize_state(session_state)

    assert session_state[state.CHAT_MESSAGES_KEY] == [
        {"role": "user", "kind": "text", "content": "existing"}
    ]


def test_append_chat_message_adds_message_to_existing_list() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    state.append_chat_message(
        session_state,
        role="user",
        kind="text",
        content="Test hypothesis.",
    )

    messages = session_state[state.CHAT_MESSAGES_KEY]
    assert isinstance(messages, list)
    assert messages[-1] == {
        "role": "user",
        "kind": "text",
        "content": "Test hypothesis.",
    }


def test_handle_shell_chat_input_records_user_and_placeholder_reply() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    state.handle_shell_chat_input(session_state, "Does wording matter?")

    messages = session_state[state.CHAT_MESSAGES_KEY]
    assert isinstance(messages, list)
    assert messages[-2] == {
        "role": "user",
        "kind": "text",
        "content": "Does wording matter?",
    }
    assert messages[-1] == {
        "role": "assistant",
        "kind": "text",
        "content": "Planner backend is not connected yet.",
    }


def test_handle_shell_action_records_placeholder_for_known_action() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    state.handle_shell_action(session_state, "generate_script")

    messages = session_state[state.CHAT_MESSAGES_KEY]
    assert isinstance(messages, list)
    assert messages[-2] == {
        "role": "user",
        "kind": "text",
        "content": "Generate script",
    }
    assert messages[-1] == {
        "role": "assistant",
        "kind": "error",
        "content": "Backend not connected yet. This shell only verifies the UI.",
    }


def test_handle_shell_action_rejects_unknown_action() -> None:
    session_state: dict[str, object] = {}
    state.initialize_state(session_state)

    try:
        state.handle_shell_action(session_state, "unknown")
    except ValueError as exc:
        assert str(exc) == "unknown shell action: unknown"
    else:
        raise AssertionError("expected ValueError")
