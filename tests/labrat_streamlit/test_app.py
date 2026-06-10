from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from labrat_streamlit import app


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
