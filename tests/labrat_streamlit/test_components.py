from __future__ import annotations

from labrat_sk.models import (
    CheckerIssue,
    ExecutionResult,
    LabratChatMessage,
    LabratSessionState,
    ReportResult,
    SavedScript,
    ScriptCheckResult,
    ToolEvent,
)
from labrat_streamlit.components import (
    ACTION_BUTTONS,
    blocking_label_for_action,
    chat_message_markdown,
    checker_issue_markdown,
    status_items_for_session,
    tool_event_markdown,
)


def test_status_items_for_session_preserve_display_order() -> None:
    session = LabratSessionState(session_id="session-1")

    assert status_items_for_session(session) == [
        ("Domain", "not connected"),
        ("Script", "none"),
        ("Execution", "not run"),
        ("Report", "not generated"),
    ]


def test_status_items_for_session_reports_script_ready_and_failed() -> None:
    ready = LabratSessionState(
        session_id="ready",
        current_script=SavedScript(script="trial_results = []"),
        latest_script_check=ScriptCheckResult(passed=True),
    )
    failed = LabratSessionState(
        session_id="failed",
        current_script=SavedScript(script="import os"),
        latest_script_check=ScriptCheckResult(
            passed=False,
            issues=[CheckerIssue(code="bad", message="Bad.")],
        ),
    )

    assert ("Script", "ready") in status_items_for_session(ready)
    assert ("Script", "check failed") in status_items_for_session(failed)


def test_status_items_for_session_reports_execution_result() -> None:
    completed = LabratSessionState(
        session_id="completed",
        latest_execution_result=ExecutionResult(
            success=True,
            trial_results=[],
            observations={"plain": [True]},
            statistics={"plain": 1.0},
        ),
    )
    failed = LabratSessionState(
        session_id="failed",
        latest_execution_result=ExecutionResult(success=False, error="boom"),
    )

    assert ("Execution", "completed") in status_items_for_session(completed)
    assert ("Execution", "failed") in status_items_for_session(failed)


def test_status_items_for_session_reports_generated_report() -> None:
    session = LabratSessionState(
        session_id="reported",
        latest_report=ReportResult(
            success=True,
            content="## Verdict\nSupported",
        ),
    )

    assert ("Report", "generated") in status_items_for_session(session)


def test_action_buttons_match_workflow_controls() -> None:
    assert ACTION_BUTTONS == [
        ("load_domain", "Load domain"),
        ("generate_script", "Generate script"),
        ("execute", "Execute"),
        ("generate_report", "Generate report"),
    ]


def test_blocking_labels_are_specific_for_each_action() -> None:
    assert blocking_label_for_action("chat") == "Thinking..."
    assert blocking_label_for_action("load_domain") == "Loading domain..."
    assert blocking_label_for_action("generate_script") == (
        "Generating and checking script..."
    )
    assert blocking_label_for_action("execute") == "Executing checked script..."
    assert blocking_label_for_action("generate_report") == "Generating report..."


def test_blocking_label_rejects_unknown_action() -> None:
    try:
        blocking_label_for_action("unknown")
    except ValueError as exc:
        assert str(exc) == "unknown blocking action: unknown"
    else:
        raise AssertionError("expected ValueError")


def test_chat_message_markdown_escapes_content_and_labels_error() -> None:
    message = LabratChatMessage(
        role="assistant",
        kind="error",
        content="<bad>",
    )

    markdown = chat_message_markdown(message)

    assert "**Assistant**" in markdown
    assert "`error`" in markdown
    assert "&lt;bad&gt;" in markdown
    assert "<bad>" not in markdown


def test_chat_message_markdown_preserves_apostrophes_in_content() -> None:
    message = LabratChatMessage(
        role="assistant",
        kind="text",
        content="'dict' object has no attribute 'wording'",
    )

    assert chat_message_markdown(message) == (
        "**Assistant**\n\n'dict' object has no attribute 'wording'"
    )


def test_chat_message_markdown_labels_user_text() -> None:
    message = LabratChatMessage(role="user", kind="text", content="Hello")

    assert chat_message_markdown(message) == "**User**\n\nHello"


def test_chat_message_markdown_leaves_report_markdown_unescaped() -> None:
    message = LabratChatMessage(
        role="assistant",
        kind="report",
        content="## Verdict\nSupported",
    )

    assert chat_message_markdown(message) == "## Verdict\nSupported"


def test_tool_event_markdown_labels_phase_and_tool() -> None:
    event = ToolEvent(
        tool_name="read_domain",
        phase="completed",
        summary="Loaded domain.",
    )

    assert tool_event_markdown(event) == "**read_domain** `completed`\n\nLoaded domain."


def test_checker_issue_markdown_labels_code_and_location() -> None:
    issue = CheckerIssue(
        code="import_not_allowed",
        message="Imports are not allowed.",
        line=1,
        column=0,
    )

    assert checker_issue_markdown(issue) == (
        "**import_not_allowed** line 1, column 0\n\nImports are not allowed."
    )
