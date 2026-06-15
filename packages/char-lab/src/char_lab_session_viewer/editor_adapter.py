from __future__ import annotations

from importlib import import_module
from typing import Any


def json_editor(
    st_module: Any,
    *,
    label: str,
    value: str,
    key: str,
    height: int,
) -> str:
    try:
        module = import_module("code_editor")
    except ImportError:
        return st_module.text_area(label, value=value, key=key, height=height)

    try:
        response = module.code_editor(
            value,
            lang="json",
            key=key,
            height=height,
            allow_reset=True,
            response_mode=["debounce", "blur"],
        )
    except Exception as exc:
        st_module.warning(f"JSON editor failed to load; using textarea. {exc}")
        return st_module.text_area(label, value=value, key=key, height=height)

    if isinstance(response, dict):
        event_type = response.get("type")
        text = response.get("text")
        if event_type and isinstance(text, str):
            return text
    return value
