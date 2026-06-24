from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    ExecutionResult,
    LabratChatMessage,
    LabratSessionState,
    WorkflowCommand,
)
from labrat_streamlit import app, state


def test_parse_args_accepts_log_level_and_ignores_streamlit_args() -> None:
    args = app.parse_args(["--log-level", "INFO", "--server.port", "8501"])

    assert args.log_level == "INFO"


def test_run_workflow_action_uses_spinner_and_invokes_action(monkeypatch) -> None:
    labels: list[str] = []
    calls: list[str] = []

    @contextmanager
    def fake_spinner(label: str) -> Iterator[None]:
        labels.append(label)
        yield

    monkeypatch.setattr(app.st, "spinner", fake_spinner)

    app._run_workflow_action("Thinking...", lambda: calls.append("ran"))

    assert labels == ["Thinking..."]
    assert calls == ["ran"]


def test_handle_pending_workflow_command_processes_and_reruns(monkeypatch) -> None:
    labels: list[str] = []
    processed: list[dict[str, Any]] = []
    reruns: list[bool] = []
    session_state: dict[str, Any] = {
        state.PENDING_COMMAND_KEY: WorkflowCommand(kind="chat", content="Hello")
    }

    @contextmanager
    def fake_spinner(label: str) -> Iterator[None]:
        labels.append(label)
        yield

    def fake_process(passed_state: dict[str, Any]) -> bool:
        processed.append(passed_state)
        return True

    monkeypatch.setattr(app.st, "spinner", fake_spinner)
    monkeypatch.setattr(app.st, "rerun", lambda: reruns.append(True))
    monkeypatch.setattr(state, "process_pending_labrat_command", fake_process)

    app._handle_pending_workflow_command(session_state)

    assert labels == ["Thinking..."]
    assert processed == [session_state]
    assert reruns == [True]


def test_render_chat_uses_fixed_height_scroll_container(monkeypatch) -> None:
    container_calls: list[dict[str, object]] = []
    chat_roles: list[str] = []
    markdown_values: list[str] = []

    @contextmanager
    def fake_container(
        *,
        height: int,
        border: bool,
        key: str,
        autoscroll: bool,
    ) -> Iterator[None]:
        container_calls.append(
            {
                "height": height,
                "border": border,
                "key": key,
                "autoscroll": autoscroll,
            }
        )
        yield

    @contextmanager
    def fake_chat_message(role: str) -> Iterator[None]:
        chat_roles.append(role)
        yield

    monkeypatch.setattr(app.st, "subheader", lambda _label: None)
    monkeypatch.setattr(app.st, "container", fake_container)
    monkeypatch.setattr(app.st, "chat_message", fake_chat_message)
    monkeypatch.setattr(app.st, "markdown", markdown_values.append)
    monkeypatch.setattr(app.st, "error", lambda _message: None)

    session = LabratSessionState(
        session_id="session-1",
        chat_messages=[
            LabratChatMessage(role="assistant", kind="text", content="Hello")
        ],
    )
    app._render_chat(
        {
            state.LABRAT_SESSION_KEY: session,
        }
    )

    assert container_calls == [
        {
            "height": 520,
            "border": True,
            "key": "labrat_chat_window",
            "autoscroll": True,
        }
    ]
    assert chat_roles == ["assistant"]
    assert markdown_values == ["**Assistant**\n\nHello"]


def test_render_chat_displays_json_payload_as_json(monkeypatch) -> None:
    chat_roles: list[str] = []
    json_values: list[dict[str, Any]] = []
    markdown_values: list[str] = []

    @contextmanager
    def fake_container(
        *,
        height: int,
        border: bool,
        key: str,
        autoscroll: bool,
    ) -> Iterator[None]:
        del height, border, key, autoscroll
        yield

    @contextmanager
    def fake_chat_message(role: str) -> Iterator[None]:
        chat_roles.append(role)
        yield

    payload = {
        "success": True,
        "statistics": {"plain": 1.0},
    }
    session = LabratSessionState(
        session_id="session-1",
        chat_messages=[
            LabratChatMessage(
                role="assistant",
                kind="json",
                content="Checked script executed.",
                payload=payload,
            )
        ],
    )
    monkeypatch.setattr(app.st, "subheader", lambda _label: None)
    monkeypatch.setattr(app.st, "container", fake_container)
    monkeypatch.setattr(app.st, "chat_message", fake_chat_message)
    monkeypatch.setattr(app.st, "markdown", markdown_values.append)
    monkeypatch.setattr(
        app.st,
        "json",
        lambda value, *, expanded: json_values.append(value),
    )
    monkeypatch.setattr(app.st, "error", lambda _message: None)

    app._render_chat({state.LABRAT_SESSION_KEY: session})

    assert chat_roles == ["assistant"]
    assert json_values == [payload]
    assert markdown_values == []


def test_render_chat_displays_report_as_markdown(monkeypatch) -> None:
    chat_roles: list[str] = []
    markdown_values: list[str] = []

    @contextmanager
    def fake_container(
        *,
        height: int,
        border: bool,
        key: str,
        autoscroll: bool,
    ) -> Iterator[None]:
        del height, border, key, autoscroll
        yield

    @contextmanager
    def fake_chat_message(role: str) -> Iterator[None]:
        chat_roles.append(role)
        yield

    session = LabratSessionState(
        session_id="session-1",
        chat_messages=[
            LabratChatMessage(
                role="assistant",
                kind="report",
                content="## Verdict\nSupported",
            )
        ],
    )
    monkeypatch.setattr(app.st, "subheader", lambda _label: None)
    monkeypatch.setattr(app.st, "container", fake_container)
    monkeypatch.setattr(app.st, "chat_message", fake_chat_message)
    monkeypatch.setattr(app.st, "markdown", markdown_values.append)
    monkeypatch.setattr(app.st, "error", lambda _message: None)

    app._render_chat({state.LABRAT_SESSION_KEY: session})

    assert chat_roles == ["assistant"]
    assert markdown_values == ["## Verdict\nSupported"]


def test_render_domain_setup_uses_workflow_session_manifest(monkeypatch) -> None:
    success_messages: list[str] = []
    metric_values: list[tuple[str, int]] = []
    json_values: list[dict[str, Any]] = []

    @contextmanager
    def fake_expander(_label: str, *, expanded: bool) -> Iterator[None]:
        assert expanded is False
        yield

    class Column:
        def __enter__(self) -> Column:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    runtime = load_toy_math_domain_runtime()
    session = LabratSessionState(
        session_id="session-1",
        domain_manifest=runtime.domain_manifest,
    )
    monkeypatch.setattr(app.st, "subheader", lambda _label: None)
    monkeypatch.setattr(app.st, "success", success_messages.append)
    monkeypatch.setattr(app.st, "info", lambda _message: None)
    monkeypatch.setattr(app.st, "caption", lambda _message: None)
    monkeypatch.setattr(
        app.st, "columns", lambda count: [Column() for _ in range(count)]
    )
    monkeypatch.setattr(
        app.st,
        "metric",
        lambda label, value: metric_values.append((label, value)),
    )
    monkeypatch.setattr(app.st, "expander", fake_expander)
    monkeypatch.setattr(
        app.st,
        "json",
        lambda value, *, expanded: json_values.append(value),
    )

    app._render_domain_setup({state.LABRAT_SESSION_KEY: session})

    assert success_messages == ["Hardwired domain connected."]
    assert ("Models", 3) in metric_values
    assert ("Functions", 3) in metric_values
    assert ("Variables", 6) in metric_values
    assert json_values[0]["domain_id"] == "toy_math_domain"


def test_render_workflow_details_shows_execution_result(monkeypatch) -> None:
    json_values: list[dict[str, Any]] = []
    labels: list[str] = []

    @contextmanager
    def fake_expander(label: str, *, expanded: bool) -> Iterator[None]:
        labels.append(label)
        assert expanded is False
        yield

    monkeypatch.setattr(app.st, "expander", fake_expander)
    monkeypatch.setattr(
        app.st,
        "json",
        lambda value, *, expanded: json_values.append(value),
    )
    monkeypatch.setattr(app.st, "markdown", lambda _value: None)
    monkeypatch.setattr(app.st, "code", lambda *_args, **_kwargs: None)

    session = LabratSessionState(
        session_id="session-1",
        latest_execution_result=ExecutionResult(
            success=True,
            trial_results=[],
            observations={"plain": [True]},
            statistics={"plain": 1.0},
        ),
    )

    app._render_workflow_details({state.LABRAT_SESSION_KEY: session})

    assert "Execution result" in labels
    assert json_values[0]["statistics"] == {"plain": 1.0}
