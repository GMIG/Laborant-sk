from __future__ import annotations

from labrat_streamlit.components import (
    ACTION_BUTTONS,
    blocking_label_for_action,
    chat_message_markdown,
    status_items,
)


def test_status_items_preserve_display_order() -> None:
    items = status_items(
        domain_status="not connected",
        script_status="none",
        execution_status="not run",
        statistics_status="not calculated",
        report_status="not generated",
    )

    assert items == [
        ("Domain", "not connected"),
        ("Script", "none"),
        ("Execution", "not run"),
        ("Statistics", "not calculated"),
        ("Report", "not generated"),
    ]


def test_action_buttons_match_shell_controls() -> None:
    assert ACTION_BUTTONS == [
        ("generate_script", "Generate script"),
        ("execute", "Execute"),
        ("calculate_statistics", "Calculate statistics"),
        ("generate_report", "Generate report"),
    ]


def test_blocking_labels_are_specific_for_each_action() -> None:
    assert blocking_label_for_action("chat") == "Thinking..."
    assert blocking_label_for_action("generate_script") == (
        "Generating and checking script..."
    )
    assert blocking_label_for_action("execute") == "Executing checked script..."
    assert blocking_label_for_action("calculate_statistics") == (
        "Calculating statistics..."
    )
    assert blocking_label_for_action("generate_report") == "Generating report..."


def test_blocking_label_rejects_unknown_action() -> None:
    try:
        blocking_label_for_action("unknown")
    except ValueError as exc:
        assert str(exc) == "unknown blocking action: unknown"
    else:
        raise AssertionError("expected ValueError")


def test_chat_message_markdown_escapes_content_and_labels_error() -> None:
    message = {
        "role": "assistant",
        "kind": "error",
        "content": "<bad>",
    }

    markdown = chat_message_markdown(message)

    assert "**Assistant**" in markdown
    assert "`error`" in markdown
    assert "&lt;bad&gt;" in markdown
    assert "<bad>" not in markdown


def test_chat_message_markdown_labels_user_text() -> None:
    message = {
        "role": "user",
        "kind": "text",
        "content": "Hello",
    }

    assert chat_message_markdown(message) == "**User**\n\nHello"
