from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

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

    app._render_chat(
        {
            state.CHAT_MESSAGES_KEY: [
                {"role": "assistant", "kind": "text", "content": "Hello"}
            ]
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
