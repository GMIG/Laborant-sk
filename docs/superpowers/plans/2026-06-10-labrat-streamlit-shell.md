# Labrat Streamlit Shell Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first runnable Labrat UI slice: a Streamlit shell that has the final app shape but no backend, LangGraph, or domain integration.

**Architecture:** Create a new `labrat_streamlit` package with UI-only state, components, and app entrypoint. The shell uses local placeholder behavior for chat and buttons so `streamlit run labrat_streamlit/app.py` works without API keys, settings changes, `labrat_sk`, LangGraph, or `toy_math_domain` changes.

**Tech Stack:** Python 3, Streamlit, pytest, existing repository ruff/pyright workflow.

---

## Scope Check

This plan implements only Stage 1 of the Labrat project. It deliberately does not create `labrat_sk`, LangGraph nodes, domain manifests, planner calls, script execution, statistics, LangSmith tracing, or real backend workflow calls.

The result is a reviewable UI shell. Later plans will connect the same shell to real backend slices.

## File Structure

Create:

- `labrat_streamlit/__init__.py`: package marker.
- `labrat_streamlit/state.py`: UI-only state keys, default state initialization, status values, chat message helpers, placeholder action messages.
- `labrat_streamlit/components.py`: pure rendering helpers for status row labels, chat message HTML/text, button labels, and backend-not-connected copy.
- `labrat_streamlit/app.py`: standalone Streamlit app entrypoint.
- `tests/labrat_streamlit/test_state.py`: tests for initialization and placeholder state transitions.
- `tests/labrat_streamlit/test_components.py`: tests for pure component helpers.

Do not create:

- `labrat_sk/`
- `tests/labrat_sk/`
- LangGraph code
- domain manifest code
- planner/executor/analyser code

---

### Task 1: Package Marker And UI State Core

**Files:**
- Create: `labrat_streamlit/__init__.py`
- Create: `labrat_streamlit/state.py`
- Test: `tests/labrat_streamlit/test_state.py`

- [ ] **Step 1: Write failing state tests**

Create `tests/labrat_streamlit/test_state.py`:

```python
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
```

- [ ] **Step 2: Run state tests to verify they fail**

Run:

```powershell
pytest tests\labrat_streamlit\test_state.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'labrat_streamlit'`.

- [ ] **Step 3: Add package marker**

Create `labrat_streamlit/__init__.py`:

```python
"""Streamlit shell for the Labrat experiment designer."""
```

- [ ] **Step 4: Implement UI-only state helpers**

Create `labrat_streamlit/state.py`:

```python
from __future__ import annotations

from typing import Any, Literal, cast


CHAT_MESSAGES_KEY = "labrat_chat_messages"
DOMAIN_STATUS_KEY = "labrat_domain_status"
SCRIPT_STATUS_KEY = "labrat_script_status"
EXECUTION_STATUS_KEY = "labrat_execution_status"
STATISTICS_STATUS_KEY = "labrat_statistics_status"
REPORT_STATUS_KEY = "labrat_report_status"
OPERATION_IN_PROGRESS_KEY = "labrat_operation_in_progress"
LAST_ERROR_KEY = "labrat_last_error"

ShellAction = Literal[
    "generate_script",
    "execute",
    "calculate_statistics",
    "generate_report",
]

ACTION_LABELS: dict[ShellAction, str] = {
    "generate_script": "Generate script",
    "execute": "Execute",
    "calculate_statistics": "Calculate statistics",
    "generate_report": "Generate report",
}


def initialize_state(session_state: dict[str, Any]) -> None:
    session_state.setdefault(
        CHAT_MESSAGES_KEY,
        [
            {
                "role": "assistant",
                "kind": "text",
                "content": "Labrat shell is ready. Backend is not connected yet.",
            }
        ],
    )
    session_state.setdefault(DOMAIN_STATUS_KEY, "not connected")
    session_state.setdefault(SCRIPT_STATUS_KEY, "none")
    session_state.setdefault(EXECUTION_STATUS_KEY, "not run")
    session_state.setdefault(STATISTICS_STATUS_KEY, "not calculated")
    session_state.setdefault(REPORT_STATUS_KEY, "not generated")
    session_state.setdefault(OPERATION_IN_PROGRESS_KEY, False)
    session_state.setdefault(LAST_ERROR_KEY, "")


def append_chat_message(
    session_state: dict[str, Any],
    *,
    role: str,
    kind: str,
    content: str,
) -> None:
    messages = session_state.setdefault(CHAT_MESSAGES_KEY, [])
    if not isinstance(messages, list):
        session_state[CHAT_MESSAGES_KEY] = []
        messages = session_state[CHAT_MESSAGES_KEY]
    messages.append({"role": role, "kind": kind, "content": content})


def handle_shell_chat_input(session_state: dict[str, Any], prompt: str) -> None:
    append_chat_message(
        session_state,
        role="user",
        kind="text",
        content=prompt,
    )
    append_chat_message(
        session_state,
        role="assistant",
        kind="text",
        content="Planner backend is not connected yet.",
    )


def handle_shell_action(session_state: dict[str, Any], action: str) -> None:
    if action not in ACTION_LABELS:
        raise ValueError(f"unknown shell action: {action}")
    resolved_action = cast(ShellAction, action)
    label = ACTION_LABELS[resolved_action]
    append_chat_message(
        session_state,
        role="user",
        kind="text",
        content=label,
    )
    append_chat_message(
        session_state,
        role="assistant",
        kind="error",
        content="Backend not connected yet. This shell only verifies the UI.",
    )
```

- [ ] **Step 5: Run state tests to verify they pass**

Run:

```powershell
pytest tests\labrat_streamlit\test_state.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit state core**

Run:

```powershell
git add labrat_streamlit\__init__.py labrat_streamlit\state.py tests\labrat_streamlit\test_state.py
git commit -m "feat: add labrat streamlit shell state"
```

Expected: commit succeeds and includes only these three paths.

---

### Task 2: Pure Component Helpers

**Files:**
- Create: `labrat_streamlit/components.py`
- Test: `tests/labrat_streamlit/test_components.py`

- [ ] **Step 1: Write failing component tests**

Create `tests/labrat_streamlit/test_components.py`:

```python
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
```

- [ ] **Step 2: Run component tests to verify they fail**

Run:

```powershell
pytest tests\labrat_streamlit\test_components.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'labrat_streamlit.components'`.

- [ ] **Step 3: Implement pure component helpers**

Create `labrat_streamlit/components.py`:

```python
from __future__ import annotations

from html import escape
from typing import Any


ACTION_BUTTONS: list[tuple[str, str]] = [
    ("generate_script", "Generate script"),
    ("execute", "Execute"),
    ("calculate_statistics", "Calculate statistics"),
    ("generate_report", "Generate report"),
]

_BLOCKING_LABELS: dict[str, str] = {
    "chat": "Thinking...",
    "generate_script": "Generating and checking script...",
    "execute": "Executing checked script...",
    "calculate_statistics": "Calculating statistics...",
    "generate_report": "Generating report...",
}


def status_items(
    *,
    domain_status: str,
    script_status: str,
    execution_status: str,
    statistics_status: str,
    report_status: str,
) -> list[tuple[str, str]]:
    return [
        ("Domain", domain_status),
        ("Script", script_status),
        ("Execution", execution_status),
        ("Statistics", statistics_status),
        ("Report", report_status),
    ]


def blocking_label_for_action(action: str) -> str:
    try:
        return _BLOCKING_LABELS[action]
    except KeyError as exc:
        raise ValueError(f"unknown blocking action: {action}") from exc


def chat_message_markdown(message: dict[str, Any]) -> str:
    role = str(message.get("role", "assistant")).title()
    kind = str(message.get("kind", "text"))
    content = escape(str(message.get("content", "")))
    if kind == "text":
        return f"**{role}**\n\n{content}"
    return f"**{role}** `{kind}`\n\n{content}"
```

- [ ] **Step 4: Run component tests to verify they pass**

Run:

```powershell
pytest tests\labrat_streamlit\test_components.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit component helpers**

Run:

```powershell
git add labrat_streamlit\components.py tests\labrat_streamlit\test_components.py
git commit -m "feat: add labrat streamlit shell components"
```

Expected: commit succeeds and includes only these two paths.

---

### Task 3: Runnable Streamlit Shell

**Files:**
- Create: `labrat_streamlit/app.py`

- [ ] **Step 1: Create the Streamlit app**

Create `labrat_streamlit/app.py`:

```python
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from char_lab.runtime_logging import add_log_level_argument, configure_runtime_logging
from labrat_streamlit import state
from labrat_streamlit.components import (
    ACTION_BUTTONS,
    blocking_label_for_action,
    chat_message_markdown,
    status_items,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    st.set_page_config(page_title="labrat-sk", layout="wide")
    session_state = _session_state()
    state.initialize_state(session_state)

    st.title("labrat-sk")
    _render_status_row(session_state)
    _render_domain_setup()
    _render_chat(session_state)
    _render_actions(session_state)
    _handle_chat_input(session_state)


def _render_status_row(session_state: dict[str, Any]) -> None:
    items = status_items(
        domain_status=str(session_state.get(state.DOMAIN_STATUS_KEY, "")),
        script_status=str(session_state.get(state.SCRIPT_STATUS_KEY, "")),
        execution_status=str(session_state.get(state.EXECUTION_STATUS_KEY, "")),
        statistics_status=str(session_state.get(state.STATISTICS_STATUS_KEY, "")),
        report_status=str(session_state.get(state.REPORT_STATUS_KEY, "")),
    )
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        with column:
            st.metric(label, value)


def _render_domain_setup() -> None:
    st.subheader("Domain setup")
    st.info("Hardwired toy_math_domain will be connected in a later stage.")
    st.caption("Future: manifest upload and external domain loading.")


def _render_chat(session_state: dict[str, Any]) -> None:
    st.subheader("Planner chat")
    messages = session_state.get(state.CHAT_MESSAGES_KEY, [])
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "assistant"))
        with st.chat_message(role):
            kind = str(message.get("kind", "text"))
            if kind == "error":
                st.error(str(message.get("content", "")))
            else:
                st.markdown(chat_message_markdown(message))


def _render_actions(session_state: dict[str, Any]) -> None:
    st.subheader("Actions")
    columns = st.columns(len(ACTION_BUTTONS))
    for column, (action, label) in zip(columns, ACTION_BUTTONS, strict=True):
        with column:
            if st.button(label, key=f"labrat_action_{action}"):
                _run_workflow_action(
                    blocking_label_for_action(action),
                    lambda action=action: state.handle_shell_action(
                        session_state,
                        action,
                    ),
                )
                st.rerun()


def _handle_chat_input(session_state: dict[str, Any]) -> None:
    prompt = st.chat_input(
        "Ask the Planner a question, enter a hypothesis, or give an instruction..."
    )
    if not prompt:
        return
    _run_workflow_action(
        blocking_label_for_action("chat"),
        lambda: state.handle_shell_chat_input(session_state, prompt),
    )
    st.rerun()


def _run_workflow_action(label: str, action: Callable[[], None]) -> None:
    with st.spinner(label):
        action()


def _session_state() -> dict[str, Any]:
    return cast(dict[str, Any], st.session_state)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run focused shell tests**

Run:

```powershell
pytest tests\labrat_streamlit -q
```

Expected: PASS.

- [ ] **Step 3: Run pyright on the new package**

Run:

```powershell
pyright labrat_streamlit tests\labrat_streamlit
```

Expected: PASS.

If `pyright` cannot accept explicit paths in this repository, run:

```powershell
pyright
```

Expected: PASS or existing unrelated errors only. Do not weaken `pyrightconfig.json`.

- [ ] **Step 4: Run ruff formatting on the new package and tests**

Run:

```powershell
ruff format labrat_streamlit tests\labrat_streamlit
```

Expected: command completes. If formatting changes files, inspect with:

```powershell
git diff -- labrat_streamlit tests\labrat_streamlit
```

- [ ] **Step 5: Run ruff lint on the new package and tests**

Run:

```powershell
ruff check labrat_streamlit tests\labrat_streamlit
```

Expected: PASS.

- [ ] **Step 6: Manual Streamlit smoke test**

Run:

```powershell
streamlit run labrat_streamlit/app.py
```

Expected:

- page title is `labrat-sk`;
- status row renders five status values;
- domain setup says `toy_math_domain` will be connected later;
- chat shows `Labrat shell is ready. Backend is not connected yet.`;
- typing in chat shows a `Thinking...` spinner and then a placeholder assistant response;
- `Generate script` shows `Generating and checking script...` and then a backend-not-connected message;
- `Execute` shows `Executing checked script...` and then a backend-not-connected message;
- `Calculate statistics` shows `Calculating statistics...` and then a backend-not-connected message;
- `Generate report` shows `Generating report...` and then a backend-not-connected message.

Stop Streamlit with `Ctrl+C` after the smoke test.

- [ ] **Step 7: Commit runnable shell**

Run:

```powershell
git add labrat_streamlit\app.py
git commit -m "feat: add runnable labrat streamlit shell"
```

Expected: commit succeeds and includes only `labrat_streamlit/app.py`, unless formatting in Step 4 changed files from Tasks 1-2. If formatting changed those files, include only the exact formatted `labrat_streamlit` and `tests/labrat_streamlit` paths.

---

### Task 4: Final Stage 1 Verification

**Files:**
- Modify only files from Tasks 1-3 if verification finds issues.

- [ ] **Step 1: Run all Stage 1 tests**

Run:

```powershell
pytest tests\labrat_streamlit -q
```

Expected: PASS.

- [ ] **Step 2: Run existing Streamlit tests**

Run:

```powershell
pytest tests\streamlit -q
```

Expected: PASS.

- [ ] **Step 3: Run lint for touched packages**

Run:

```powershell
ruff check labrat_streamlit tests\labrat_streamlit
```

Expected: PASS.

- [ ] **Step 4: Run project type check**

Run:

```powershell
pyright
```

Expected: PASS. If there are unrelated pre-existing type errors, record them in the final summary and do not change unrelated files.

- [ ] **Step 5: Confirm no backend package was created**

Run:

```powershell
Test-Path labrat_sk
```

Expected: `False`.

- [ ] **Step 6: Commit verification fixes if needed**

If Steps 1-5 required fixes, run:

```powershell
git add labrat_streamlit tests\labrat_streamlit
git commit -m "fix: verify labrat streamlit shell"
```

If no files changed, skip this commit.

---

## Stage 1 Review Checkpoint

Stop after Stage 1. The user should review:

- `labrat_streamlit/app.py`
- `labrat_streamlit/state.py`
- `labrat_streamlit/components.py`
- `tests/labrat_streamlit/`

Do not proceed to DomainManifest work until the user approves this shell.

## Later Stage Boundaries

These are not implemented by this plan:

1. Stage 2: hardwired `toy_math_domain` interface, `DomainRuntime`, and `DomainManifest`.
2. Stage 3: Planner graph with executor/analyser stubs.
3. Stage 4: restricted script executor with emulated checked scripts.
4. Stage 5: evaluator scalar adapter and statistics.
