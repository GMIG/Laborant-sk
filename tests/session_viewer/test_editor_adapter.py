from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from char_lab_session_viewer.editor_adapter import json_editor


class FakeStreamlit:
    def __init__(self) -> None:
        self.text_area_calls: list[dict[str, Any]] = []
        self.warning_messages: list[str] = []

    def text_area(self, label: str, value: str, key: str, height: int) -> str:
        self.text_area_calls.append(
            {"label": label, "value": value, "key": key, "height": height}
        )
        return value + "\nchanged"

    def warning(self, message: str) -> None:
        self.warning_messages.append(message)


def test_json_editor_falls_back_to_text_area_without_code_editor(
    monkeypatch,
) -> None:
    fake_st = FakeStreamlit()

    def missing_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(
        "char_lab_session_viewer.editor_adapter.import_module",
        missing_import,
    )

    result = json_editor(
        fake_st,
        label="Session JSON",
        value="{}",
        key="session-json",
        height=500,
    )

    assert result == "{}\nchanged"
    assert fake_st.text_area_calls == [
        {
            "label": "Session JSON",
            "value": "{}",
            "key": "session-json",
            "height": 500,
        }
    ]
    assert fake_st.warning_messages == []


def test_json_editor_uses_code_editor_when_available(monkeypatch) -> None:
    fake_st = FakeStreamlit()
    calls: list[dict[str, Any]] = []

    def fake_code_editor(value: str, **kwargs: Any) -> dict[str, str]:
        calls.append({"value": value, **kwargs})
        return {"type": "blur", "text": '{"ok": true}'}

    module = SimpleNamespace(code_editor=fake_code_editor)
    monkeypatch.setattr(
        "char_lab_session_viewer.editor_adapter.import_module",
        lambda name: module,
    )

    result = json_editor(
        fake_st,
        label="Session JSON",
        value="{}",
        key="session-json",
        height=500,
    )

    assert result == '{"ok": true}'
    assert calls[0]["value"] == "{}"
    assert calls[0]["lang"] == "json"
    assert calls[0]["key"] == "session-json"
    assert calls[0]["height"] == 500
    assert calls[0]["response_mode"] == ["debounce", "blur"]
    assert fake_st.text_area_calls == []


def test_json_editor_ignores_initial_code_editor_default(monkeypatch) -> None:
    fake_st = FakeStreamlit()

    def fake_code_editor(value: str, **kwargs: Any) -> dict[str, str]:
        return {
            "id": "",
            "type": "",
            "lang": "",
            "text": "",
            "selected": "",
            "cursor": "",
        }

    module = SimpleNamespace(code_editor=fake_code_editor)
    monkeypatch.setattr(
        "char_lab_session_viewer.editor_adapter.import_module",
        lambda name: module,
    )

    result = json_editor(
        fake_st,
        label="Session JSON",
        value='{"session_id": "active"}',
        key="session-json",
        height=500,
    )

    assert result == '{"session_id": "active"}'
