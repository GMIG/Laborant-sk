from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

from labrat_sk.models import DomainRuntime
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


class _ManifestStub:
    def model_dump(self, *, mode: str) -> dict[str, Any]:
        assert mode == "json"
        return {
            "domain_id": "toy_math_domain",
            "models": [{"name": "ArithmeticOperation"}],
            "functions": [{"name": "run_math_model"}],
            "variables": [{"variable_id": "presentation.wording"}],
        }


class _RuntimeStub:
    domain_manifest = _ManifestStub()


def test_connect_domain_runtime_stores_json_manifest(monkeypatch) -> None:
    session_state: dict[str, Any] = {}

    monkeypatch.setattr(
        app,
        "load_toy_math_domain_runtime",
        lambda: cast(DomainRuntime, _RuntimeStub()),
    )

    app._connect_domain_runtime(session_state)

    assert session_state[state.DOMAIN_STATUS_KEY] == "connected"
    assert session_state[state.DOMAIN_MANIFEST_KEY] == {
        "domain_id": "toy_math_domain",
        "models": [{"name": "ArithmeticOperation"}],
        "functions": [{"name": "run_math_model"}],
        "variables": [{"variable_id": "presentation.wording"}],
    }


def test_connect_domain_runtime_does_not_reload_existing_manifest(monkeypatch) -> None:
    session_state: dict[str, Any] = {
        state.DOMAIN_STATUS_KEY: "connected",
        state.DOMAIN_MANIFEST_KEY: {"domain_id": "existing"},
    }

    def fail_if_called() -> DomainRuntime:
        raise AssertionError("runtime should not be reloaded")

    monkeypatch.setattr(app, "load_toy_math_domain_runtime", fail_if_called)

    app._connect_domain_runtime(session_state)

    assert session_state[state.DOMAIN_MANIFEST_KEY] == {"domain_id": "existing"}
