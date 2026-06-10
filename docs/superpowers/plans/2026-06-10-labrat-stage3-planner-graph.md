# Labrat Stage 3 Planner Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Stage 3 of Labrat: a LangGraph-backed Planner workflow that uses the approved Planner prompt, records visible tool events, and connects the Streamlit shell to real workflow state while keeping execution, statistics, and report generation as explicit stubs.

**Architecture:** Add Labrat-owned workflow state models, settings, prompt rendering, Planner decision parsing, deterministic Planner tool nodes, and a single top-level LangGraph. Streamlit remains thin: it submits chat/action commands to `labrat_sk.workflow`, stores the returned `LabratSessionState`, and renders messages/status from that state. Real checked-script execution, real statistics, and real analyser report generation remain out of scope and are represented by user-command stub nodes.

**Tech Stack:** Python 3.13, Pydantic v2, LangGraph, LangChain message types, existing `char_lab` LLM client helpers, Streamlit, pytest, ruff, pyright.

---

## Scope Check

This plan implements only Stage 3 from [2026-06-10-labrat-implementation-roadmap.md](2026-06-10-labrat-implementation-roadmap.md).

In scope:

- `LabratSessionState`, `LabratWorkflowStatus`, chat, event, command, and Planner decision models.
- Labrat settings for Planner LLM and workflow retry limits.
- Lightweight LangSmith/LangGraph runnable config helper with no-op behavior when disabled.
- Planner prompt rendering from [labrat_planner_stage3.md](../../../prompts/labrat_planner_stage3.md).
- Planner decision parsing from a strict JSON object.
- Injectable Planner client so tests use deterministic fake clients.
- Deterministic Stage 3 Planner tools:
  - `read_domain`;
  - `resolve_hypothesis`;
  - `select_variables`;
  - `define_conditions`;
  - `construct_probe_input`;
  - `run_probe`;
  - `analyse_probe`;
  - `test_evaluator`;
  - `generate_script`;
  - `check_script`.
- A single top-level LangGraph with router and tool-dispatch nodes.
- Workflow public helpers for chat input and action buttons.
- Streamlit integration through `labrat_sk.workflow`.
- Visible tool-event rendering in chat.

Out of scope:

- Real restricted script execution.
- Real statistics functions.
- Real analyser LLM.
- Production-grade sandboxing.
- External domain loading.
- Persistence or run history.
- Real LangSmith datasets/evaluations/prompt management.

Important Stage 3 implementation choices:

- The Planner prompt is already committed at `prompts/labrat_planner_stage3.md`.
- Stage 3 updates that prompt to add a machine-readable JSON output contract.
- Production Planner calls may use a real chat model, but all tests use fake Planner clients.
- Stage 3 `run_probe` is a deterministic planning probe that returns a synthetic toy-domain result. It does not call the final script executor and does not count as experiment evidence.
- `execute_checked_script`, `calculate_statistics`, and `generate_report` are graph user-command nodes, not Planner tools.

## File Structure

Create:

- `labrat_sk/settings.py`: Labrat settings parser for Planner/analyser settings, retry limits, LangSmith flags, and prompt path.
- `labrat_sk/tracing.py`: no-op/optional RunnableConfig builder for LangGraph invocations.
- `labrat_sk/planner.py`: prompt renderer, Planner decision parser, and real/fake Planner client boundary.
- `labrat_sk/planner_tools.py`: deterministic Stage 3 Planner tool implementations.
- `labrat_sk/graph.py`: LangGraph state schema, nodes, routers, graph builder.
- `labrat_sk/workflow.py`: thin public API called by Streamlit.
- `tests/labrat_sk/test_settings.py`
- `tests/labrat_sk/test_tracing.py`
- `tests/labrat_sk/test_planner.py`
- `tests/labrat_sk/test_planner_tools.py`
- `tests/labrat_sk/test_graph.py`
- `tests/labrat_sk/test_workflow.py`

Modify:

- `labrat_sk/models.py`: add Stage 3 workflow, event, command, and Planner decision contracts.
- `prompts/labrat_planner_stage3.md`: add strict JSON output contract.
- `labrat_streamlit/state.py`: add `LABRAT_SESSION_KEY` and helpers to store serialized Labrat session state.
- `labrat_streamlit/components.py`: render `tool_event`, `script`, and structured assistant messages.
- `labrat_streamlit/app.py`: replace shell-only handlers with `labrat_sk.workflow` calls.
- `tests/labrat_streamlit/test_state.py`
- `tests/labrat_streamlit/test_components.py`
- `tests/labrat_streamlit/test_app.py`

Do not create in Stage 3:

- `labrat_sk/script_runner.py`
- `labrat_sk/statistics.py`
- `labrat_sk/analyser.py`
- `tests/labrat_sk/test_script_runner.py`
- `tests/labrat_sk/test_statistics.py`
- `tests/labrat_sk/test_analyser.py`

---

### Task 1: Add Stage 3 Workflow Model Contracts

**Files:**
- Modify: `labrat_sk/models.py`
- Create: `tests/labrat_sk/test_workflow_models.py`

- [ ] **Step 1: Write failing workflow model tests**

Create `tests/labrat_sk/test_workflow_models.py`:

```python
from __future__ import annotations

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    LabratChatMessage,
    LabratSessionState,
    LabratToolEvent,
    LabratWorkflowStatus,
    PlannerDecision,
    PlannerToolCall,
    WorkflowCommand,
)


def test_workflow_status_defaults_match_stage_three_start() -> None:
    status = LabratWorkflowStatus()

    assert status.domain_status == "not connected"
    assert status.hypothesis_status == "empty"
    assert status.variable_status == "not_selected"
    assert status.condition_status == "not_defined"
    assert status.probe_status == "not_run"
    assert status.evaluator_status == "not_tested"
    assert status.script_status == "none"
    assert status.execution_status == "not_run"
    assert status.statistics_status == "not_calculated"
    assert status.report_status == "not_generated"
    assert status.script_generation_attempts == 0
    assert status.checker_feedback_count == 0
    assert status.execution_feedback_count == 0
    assert status.probe_call_count == 0


def test_labrat_session_state_serializes_domain_manifest() -> None:
    runtime = load_toy_math_domain_runtime()

    session = LabratSessionState(
        session_id="session-1",
        domain_manifest=runtime.domain_manifest,
    )

    payload = session.model_dump(mode="json")

    assert payload["session_id"] == "session-1"
    assert payload["domain_manifest"]["domain_id"] == "toy_math_domain"
    assert payload["workflow_status"]["domain_status"] == "not connected"
    assert payload["chat_messages"] == []
    assert payload["tool_events"] == []


def test_chat_messages_and_tool_events_are_structured() -> None:
    message = LabratChatMessage(
        role="assistant",
        kind="tool_event",
        content="completed: Domain manifest loaded.",
        payload={"tool_name": "read_domain"},
    )
    event = LabratToolEvent(
        event_id="evt-1",
        tool_name="read_domain",
        phase="completed",
        message="Domain manifest loaded.",
        payload={"domain_id": "toy_math_domain"},
    )

    assert message.model_dump(mode="json")["kind"] == "tool_event"
    assert event.model_dump(mode="json")["phase"] == "completed"


def test_planner_decision_supports_message_question_and_tool_call() -> None:
    message = PlannerDecision(kind="message", content="Ready.")
    question = PlannerDecision(kind="question", content="Which variable?")
    tool = PlannerDecision(
        kind="tool_call",
        tool_call=PlannerToolCall(
            tool_name="resolve_hypothesis",
            tool_input={"hypothesis": "Test wording."},
        ),
    )

    assert message.content == "Ready."
    assert question.kind == "question"
    assert tool.tool_call is not None
    assert tool.tool_call.tool_name == "resolve_hypothesis"


def test_workflow_command_supports_chat_and_actions() -> None:
    chat = WorkflowCommand(kind="chat", content="Does wording matter?")
    action = WorkflowCommand(kind="generate_script")

    assert chat.kind == "chat"
    assert chat.content == "Does wording matter?"
    assert action.kind == "generate_script"
```

- [ ] **Step 2: Run model tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_workflow_models.py -q
```

Expected: FAIL with import errors for the new model names.

- [ ] **Step 3: Add workflow models**

Append these contracts to `labrat_sk/models.py` after `DomainRuntime`:

```python
WorkflowCommandKind = Literal[
    "chat",
    "generate_script",
    "execute",
    "calculate_statistics",
    "generate_report",
]
PlannerToolName = Literal[
    "read_domain",
    "resolve_hypothesis",
    "select_variables",
    "define_conditions",
    "construct_probe_input",
    "run_probe",
    "analyse_probe",
    "test_evaluator",
    "generate_script",
    "check_script",
]
PlannerDecisionKind = Literal["message", "question", "tool_call"]
ChatRole = Literal["user", "assistant", "tool"]
ChatMessageKind = Literal["text", "error", "tool_event", "script", "json"]
ToolEventPhase = Literal["started", "completed", "error", "blocked"]


class LabratWorkflowStatus(BaseModel):
    domain_status: Literal["not connected", "connected", "ready", "error"] = (
        "not connected"
    )
    hypothesis_status: Literal[
        "empty",
        "unresolved",
        "needs_user_clarification",
        "resolved",
        "unsupported",
    ] = "empty"
    variable_status: Literal["not_selected", "selected", "needs_revision"] = (
        "not_selected"
    )
    condition_status: Literal["not_defined", "defined", "needs_revision"] = (
        "not_defined"
    )
    probe_status: Literal["not_run", "running", "failed", "succeeded"] = "not_run"
    evaluator_status: Literal[
        "not_tested",
        "failed",
        "scalar_ok",
        "scalar_invalid",
    ] = "not_tested"
    script_status: Literal["none", "generated", "check_failed", "checked"] = "none"
    execution_status: Literal["not_run", "running", "failed", "completed"] = (
        "not_run"
    )
    statistics_status: Literal["not_calculated", "failed", "calculated"] = (
        "not_calculated"
    )
    report_status: Literal["not_generated", "failed", "generated"] = (
        "not_generated"
    )
    script_generation_attempts: int = 0
    checker_feedback_count: int = 0
    execution_feedback_count: int = 0
    probe_call_count: int = 0


class WorkflowCommand(BaseModel):
    kind: WorkflowCommandKind
    content: str = ""


class LabratChatMessage(BaseModel):
    role: ChatRole
    kind: ChatMessageKind = "text"
    content: str
    payload: dict[str, Any] = Field(default_factory=dict)


class LabratToolEvent(BaseModel):
    event_id: str
    tool_name: str
    phase: ToolEventPhase
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)


class PlannerToolCall(BaseModel):
    tool_name: PlannerToolName
    tool_input: dict[str, Any] = Field(default_factory=dict)


class PlannerDecision(BaseModel):
    kind: PlannerDecisionKind
    content: str = ""
    tool_call: PlannerToolCall | None = None

    @model_validator(mode="after")
    def _validate_tool_call(self) -> PlannerDecision:
        if self.kind == "tool_call" and self.tool_call is None:
            raise ValueError("tool_call decision requires tool_call")
        if self.kind != "tool_call" and self.tool_call is not None:
            raise ValueError("only tool_call decisions may include tool_call")
        return self


class LabratSessionState(BaseModel):
    session_id: str
    turn_index: int = 0
    domain_manifest: DomainManifest | None = None
    workflow_status: LabratWorkflowStatus = Field(
        default_factory=LabratWorkflowStatus
    )
    chat_messages: list[LabratChatMessage] = Field(default_factory=list)
    tool_events: list[LabratToolEvent] = Field(default_factory=list)
    active_hypothesis: str = ""
    selected_variables: dict[str, Any] = Field(default_factory=dict)
    defined_conditions: list[dict[str, Any]] = Field(default_factory=list)
    probe_results: list[dict[str, Any]] = Field(default_factory=list)
    evaluator_test_results: list[dict[str, Any]] = Field(default_factory=list)
    generated_script: str = ""
    checker_feedback: list[dict[str, Any]] = Field(default_factory=list)
    execution_feedback: list[dict[str, Any]] = Field(default_factory=list)
    latest_tool_results: list[dict[str, Any]] = Field(default_factory=list)
```

Also update the existing import line in `labrat_sk/models.py`:

```python
from pydantic import BaseModel, ConfigDict, Field, model_validator
```

- [ ] **Step 4: Run model tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_workflow_models.py -q
```

Expected: PASS.

- [ ] **Step 5: Run existing manifest/domain model tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_models.py tests\labrat_sk\test_manifest.py tests\labrat_sk\test_domain.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit workflow models**

Run:

```powershell
git add labrat_sk\models.py tests\labrat_sk\test_workflow_models.py
git commit -m "feat: add labrat workflow state models"
```

Expected: commit includes only those two paths.

---

### Task 2: Add Labrat Settings And Tracing Config

**Files:**
- Create: `labrat_sk/settings.py`
- Create: `labrat_sk/tracing.py`
- Create: `tests/labrat_sk/test_settings.py`
- Create: `tests/labrat_sk/test_tracing.py`

- [ ] **Step 1: Write failing settings tests**

Create `tests/labrat_sk/test_settings.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

from labrat_sk.settings import load_labrat_settings


def test_load_labrat_settings_uses_defaults_without_settings_json(tmp_path: Path) -> None:
    settings = load_labrat_settings(tmp_path)

    assert settings.planner.provider == "ollama"
    assert settings.planner.model == "llama3.2:3b"
    assert settings.planner.temperature == 0.2
    assert settings.planner.max_tokens == 3000
    assert settings.planner.timeout_seconds == 60
    assert settings.planner.prompt_path == tmp_path / "prompts" / "labrat_planner_stage3.md"
    assert settings.script_feedback_retries == 2
    assert settings.max_probe_calls == 4
    assert settings.max_script_loop_depth == 3
    assert settings.max_loop_iterations == 20
    assert settings.langsmith.enabled is False
    assert settings.langsmith.project == "labrat-sk-dev"


def test_load_labrat_settings_reads_labrat_section(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "labrat": {
                    "planner": {
                        "provider": "openrouter",
                        "model": "openai/gpt-4.1-mini",
                        "temperature": 0.1,
                        "max_tokens": 1234,
                        "timeout_seconds": 45,
                        "prompt_path": "prompts/custom_labrat.md",
                    },
                    "script_feedback_retries": 1,
                    "max_probe_calls": 2,
                    "max_script_loop_depth": 2,
                    "max_loop_iterations": 9,
                    "langsmith": {
                        "enabled": True,
                        "project": "custom-project",
                        "tags": ["custom", "labrat"],
                        "include_generated_script": False,
                        "include_trial_results": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    settings = load_labrat_settings(tmp_path)

    assert settings.planner.provider == "openrouter"
    assert settings.planner.model == "openai/gpt-4.1-mini"
    assert settings.planner.prompt_path == tmp_path / "prompts" / "custom_labrat.md"
    assert settings.script_feedback_retries == 1
    assert settings.max_probe_calls == 2
    assert settings.max_script_loop_depth == 2
    assert settings.max_loop_iterations == 9
    assert settings.langsmith.enabled is True
    assert settings.langsmith.project == "custom-project"
    assert settings.langsmith.tags == ["custom", "labrat"]
    assert settings.langsmith.include_generated_script is False
    assert settings.langsmith.include_trial_results is False
```

- [ ] **Step 2: Write failing tracing tests**

Create `tests/labrat_sk/test_tracing.py`:

```python
from __future__ import annotations

from labrat_sk.models import LabratSessionState, WorkflowCommand
from labrat_sk.settings import LabratLangSmithSettings, LabratSettings
from labrat_sk.tracing import build_runnable_config


def test_build_runnable_config_is_empty_when_langsmith_disabled() -> None:
    settings = LabratSettings(langsmith=LabratLangSmithSettings(enabled=False))
    session = LabratSessionState(session_id="session-1", turn_index=3)
    command = WorkflowCommand(kind="chat", content="hello")

    config = build_runnable_config(
        settings=settings,
        session=session,
        command=command,
    )

    assert config == {}


def test_build_runnable_config_includes_run_name_tags_and_metadata_when_enabled() -> None:
    settings = LabratSettings(
        langsmith=LabratLangSmithSettings(
            enabled=True,
            project="labrat-sk-dev",
            tags=["labrat-sk", "toy_math_domain"],
        )
    )
    session = LabratSessionState(session_id="session-1", turn_index=3)
    command = WorkflowCommand(kind="generate_script")

    config = build_runnable_config(
        settings=settings,
        session=session,
        command=command,
    )

    assert config["run_name"] == "labrat.session.session-1.generate_script.3"
    assert config["tags"] == ["labrat-sk", "toy_math_domain"]
    assert config["metadata"] == {
        "session_id": "session-1",
        "turn_index": 3,
        "command": "generate_script",
        "domain_id": None,
        "script_attempt": 0,
        "checker_feedback_count": 0,
        "execution_feedback_count": 0,
    }
```

- [ ] **Step 3: Run settings/tracing tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_settings.py tests\labrat_sk\test_tracing.py -q
```

Expected: FAIL because `labrat_sk.settings` and `labrat_sk.tracing` do not exist.

- [ ] **Step 4: Implement settings**

Create `labrat_sk/settings.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from char_lab.config import find_project_root, merge_llm_settings
from char_lab.models import LLMSettings


def _resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _load_settings_payload(project_root: Path) -> dict[str, Any]:
    settings_path = project_root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


class LabratLangSmithSettings(BaseModel):
    enabled: bool = False
    project: str = "labrat-sk-dev"
    tags: list[str] = Field(default_factory=lambda: ["labrat-sk", "toy_math_domain"])
    include_generated_script: bool = True
    include_trial_results: bool = True


class LabratSettings(BaseModel):
    planner: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            provider="ollama",
            model="llama3.2:3b",
            temperature=0.2,
            max_tokens=3000,
            timeout_seconds=60,
            prompt_path=Path("prompts") / "labrat_planner_stage3.md",
        )
    )
    analyser: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            provider="ollama",
            model="llama3.2:3b",
            temperature=0.2,
            max_tokens=1200,
            timeout_seconds=60,
        )
    )
    script_feedback_retries: int = Field(default=2, ge=0)
    max_probe_calls: int = Field(default=4, ge=0)
    max_script_loop_depth: int = Field(default=3, ge=1)
    max_loop_iterations: int = Field(default=20, ge=1)
    langsmith: LabratLangSmithSettings = Field(default_factory=LabratLangSmithSettings)


def _llm_settings(
    labrat_section: dict[str, Any],
    name: str,
    default: LLMSettings,
    project_root: Path,
) -> LLMSettings:
    value = labrat_section.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"settings.json labrat.{name} must be an object")
    merged = merge_llm_settings(default, LLMSettings.model_validate(value))
    return merged.model_copy(
        update={"prompt_path": _resolve_path(project_root, merged.prompt_path)}
    )


def load_labrat_settings(project_root: Path | None = None) -> LabratSettings:
    root = (project_root or find_project_root()).resolve()
    payload = _load_settings_payload(root)
    labrat = _section(payload, "labrat")
    defaults = LabratSettings()

    return LabratSettings(
        planner=_llm_settings(labrat, "planner", defaults.planner, root),
        analyser=_llm_settings(labrat, "analyser", defaults.analyser, root),
        script_feedback_retries=labrat.get(
            "script_feedback_retries",
            defaults.script_feedback_retries,
        ),
        max_probe_calls=labrat.get("max_probe_calls", defaults.max_probe_calls),
        max_script_loop_depth=labrat.get(
            "max_script_loop_depth",
            defaults.max_script_loop_depth,
        ),
        max_loop_iterations=labrat.get(
            "max_loop_iterations",
            defaults.max_loop_iterations,
        ),
        langsmith=LabratLangSmithSettings.model_validate(
            labrat.get("langsmith", defaults.langsmith.model_dump())
        ),
    )
```

- [ ] **Step 5: Implement tracing**

Create `labrat_sk/tracing.py`:

```python
from __future__ import annotations

from typing import Any

from labrat_sk.models import LabratSessionState, WorkflowCommand
from labrat_sk.settings import LabratSettings


def _domain_id(session: LabratSessionState) -> str | None:
    if session.domain_manifest is None:
        return None
    return session.domain_manifest.domain_id


def build_runnable_config(
    *,
    settings: LabratSettings,
    session: LabratSessionState,
    command: WorkflowCommand,
) -> dict[str, Any]:
    if not settings.langsmith.enabled:
        return {}

    status = session.workflow_status
    return {
        "run_name": f"labrat.session.{session.session_id}.{command.kind}.{session.turn_index}",
        "tags": list(settings.langsmith.tags),
        "metadata": {
            "session_id": session.session_id,
            "turn_index": session.turn_index,
            "command": command.kind,
            "domain_id": _domain_id(session),
            "script_attempt": status.script_generation_attempts,
            "checker_feedback_count": status.checker_feedback_count,
            "execution_feedback_count": status.execution_feedback_count,
        },
    }
```

- [ ] **Step 6: Run settings/tracing tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_settings.py tests\labrat_sk\test_tracing.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit settings and tracing**

Run:

```powershell
git add labrat_sk\settings.py labrat_sk\tracing.py tests\labrat_sk\test_settings.py tests\labrat_sk\test_tracing.py
git commit -m "feat: add labrat settings and tracing config"
```

Expected: commit includes only those four paths.

---

### Task 3: Add Planner Prompt Rendering And Decision Parsing

**Files:**
- Modify: `prompts/labrat_planner_stage3.md`
- Create: `labrat_sk/planner.py`
- Create: `tests/labrat_sk/test_planner.py`

- [ ] **Step 1: Add failing Planner tests**

Create `tests/labrat_sk/test_planner.py`:

```python
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import LabratSessionState, PlannerDecision, WorkflowCommand
from labrat_sk.planner import (
    AsyncChatPlannerClient,
    parse_planner_decision,
    render_planner_prompt,
)
from labrat_sk.settings import LabratSettings


def test_render_planner_prompt_replaces_all_template_variables() -> None:
    runtime = load_toy_math_domain_runtime()
    session = LabratSessionState(
        session_id="session-1",
        domain_manifest=runtime.domain_manifest,
        active_hypothesis="Test whether wording changes accuracy.",
    )
    session.workflow_status.domain_status = "connected"

    prompt = render_planner_prompt(
        session=session,
        command=WorkflowCommand(kind="chat", content="Does wording matter?"),
        available_tools=["read_domain", "resolve_hypothesis"],
        prompt_path=Path("prompts/labrat_planner_stage3.md"),
    )

    assert "{{" not in prompt
    assert "CURRENT_WORKFLOW_STATUS_JSON" not in prompt
    assert '"domain_status": "connected"' in prompt
    assert '"domain_id": "toy_math_domain"' in prompt
    assert '"read_domain"' in prompt
    assert "Does wording matter?" in prompt


def test_parse_planner_decision_accepts_message_json() -> None:
    decision = parse_planner_decision(
        '{"kind": "message", "content": "Please provide a hypothesis."}'
    )

    assert decision == PlannerDecision(
        kind="message",
        content="Please provide a hypothesis.",
    )


def test_parse_planner_decision_accepts_tool_call_json() -> None:
    decision = parse_planner_decision(
        """
        {
          "kind": "tool_call",
          "tool_call": {
            "tool_name": "resolve_hypothesis",
            "tool_input": {"hypothesis": "Test wording."}
          }
        }
        """
    )

    assert decision.tool_call is not None
    assert decision.tool_call.tool_name == "resolve_hypothesis"
    assert decision.tool_call.tool_input == {"hypothesis": "Test wording."}


def test_parse_planner_decision_rejects_non_json_text() -> None:
    try:
        parse_planner_decision("I think we should test wording.")
    except ValueError as exc:
        assert "Planner response must be JSON" in str(exc)
    else:
        raise AssertionError("expected ValueError")


class _FakeChatModel:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[Any] = []
        self.config: Any = None

    async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
        self.messages = messages
        self.config = config
        return AIMessage(content=self.response)


def test_async_chat_planner_client_invokes_chat_model() -> None:
    runtime = load_toy_math_domain_runtime()
    session = LabratSessionState(
        session_id="session-1",
        domain_manifest=runtime.domain_manifest,
    )
    chat_model = _FakeChatModel('{"kind": "message", "content": "Ready."}')
    client = AsyncChatPlannerClient(
        chat_model=chat_model,
        settings=LabratSettings(),
        prompt_path=Path("prompts/labrat_planner_stage3.md"),
    )

    decision = asyncio.run(
        client.adecide(
            session=session,
            command=WorkflowCommand(kind="chat", content="hello"),
            available_tools=["read_domain"],
            config={"metadata": {"test": True}},
        )
    )

    assert decision == PlannerDecision(kind="message", content="Ready.")
    assert len(chat_model.messages) == 1
    assert "Labrat Planner" in str(chat_model.messages[0].content)
    assert chat_model.config == {"metadata": {"test": True}}
```

- [ ] **Step 2: Run Planner tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_planner.py -q
```

Expected: FAIL because `labrat_sk.planner` does not exist.

- [ ] **Step 3: Add JSON output contract to Planner prompt**

Modify `prompts/labrat_planner_stage3.md` under `## Response Rules`.

Replace:

```markdown
Return exactly one of:

1. A normal assistant message to the user.
2. One targeted clarification question.
3. One valid Planner tool call from `AVAILABLE_PLANNER_TOOLS_JSON`.
```

with:

```markdown
Return exactly one JSON object and no surrounding prose.

For a normal assistant message:

```json
{"kind": "message", "content": "Short user-facing message."}
```

For a targeted clarification question:

```json
{"kind": "question", "content": "Which condition should we compare?"}
```

For one valid Planner tool call:

```json
{
  "kind": "tool_call",
  "tool_call": {
    "tool_name": "resolve_hypothesis",
    "tool_input": {"hypothesis": "Test whether wording changes accuracy."}
  }
}
```

`tool_name` must be one of `AVAILABLE_PLANNER_TOOLS_JSON`.
```

- [ ] **Step 4: Implement Planner module**

Create `labrat_sk/planner.py`:

```python
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import SystemMessage

from labrat_sk.models import (
    LabratSessionState,
    PlannerDecision,
    PlannerToolName,
    WorkflowCommand,
)
from labrat_sk.settings import LabratSettings


def _json_block(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _experiment_state(session: LabratSessionState) -> dict[str, Any]:
    return {
        "active_hypothesis": session.active_hypothesis,
        "selected_variables": session.selected_variables,
        "defined_conditions": session.defined_conditions,
        "probe_results": session.probe_results,
        "evaluator_test_results": session.evaluator_test_results,
        "generated_script": session.generated_script,
        "checker_feedback": session.checker_feedback,
        "execution_feedback": session.execution_feedback,
    }


def _chat_history(session: LabratSessionState) -> str:
    lines: list[str] = []
    for message in session.chat_messages[-20:]:
        lines.append(f"{message.role} [{message.kind}]: {message.content}")
    return "\n".join(lines)


def render_planner_prompt(
    *,
    session: LabratSessionState,
    command: WorkflowCommand,
    available_tools: Sequence[PlannerToolName],
    prompt_path: Path,
) -> str:
    template = prompt_path.read_text(encoding="utf-8")
    domain_manifest = (
        session.domain_manifest.model_dump(mode="json")
        if session.domain_manifest is not None
        else {}
    )
    replacements = {
        "{{CURRENT_WORKFLOW_STATUS_JSON}}": _json_block(
            session.workflow_status.model_dump(mode="json")
        ),
        "{{DOMAIN_MANIFEST_JSON}}": _json_block(domain_manifest),
        "{{EXPERIMENT_STATE_JSON}}": _json_block(_experiment_state(session)),
        "{{AVAILABLE_PLANNER_TOOLS_JSON}}": _json_block(list(available_tools)),
        "{{RECENT_CHAT_HISTORY}}": _chat_history(session),
        "{{LATEST_INPUT}}": command.content or command.kind,
        "{{LATEST_TOOL_RESULTS_JSON}}": _json_block(session.latest_tool_results),
        "{{CHECKER_FEEDBACK_JSON}}": _json_block(session.checker_feedback),
        "{{EXECUTION_FEEDBACK_JSON}}": _json_block(session.execution_feedback),
    }
    prompt = template
    for marker, value in replacements.items():
        prompt = prompt.replace(marker, value)
    return prompt


def parse_planner_decision(raw_text: str) -> PlannerDecision:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Planner response must be JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("Planner response must be a JSON object")
    return PlannerDecision.model_validate(payload)


class AsyncChatPlannerClient:
    def __init__(
        self,
        *,
        chat_model: Any,
        settings: LabratSettings,
        prompt_path: Path,
    ) -> None:
        self._chat_model = chat_model
        self._settings = settings
        self._prompt_path = prompt_path

    async def adecide(
        self,
        *,
        session: LabratSessionState,
        command: WorkflowCommand,
        available_tools: Sequence[PlannerToolName],
        config: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        prompt = render_planner_prompt(
            session=session,
            command=command,
            available_tools=available_tools,
            prompt_path=self._prompt_path,
        )
        response = await self._chat_model.ainvoke(
            [SystemMessage(content=prompt)],
            config=config,
        )
        return parse_planner_decision(str(response.content))
```

- [ ] **Step 5: Run Planner tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_planner.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit Planner prompt rendering**

Run:

```powershell
git add prompts\labrat_planner_stage3.md labrat_sk\planner.py tests\labrat_sk\test_planner.py
git commit -m "feat: add labrat planner prompt renderer"
```

Expected: commit includes only those three paths.

---

### Task 4: Add Deterministic Stage 3 Planner Tools

**Files:**
- Create: `labrat_sk/planner_tools.py`
- Create: `tests/labrat_sk/test_planner_tools.py`

- [ ] **Step 1: Write failing Planner tool tests**

Create `tests/labrat_sk/test_planner_tools.py`:

```python
from __future__ import annotations

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import LabratSessionState
from labrat_sk.planner_tools import (
    TOOL_FUNCTIONS,
    analyse_probe,
    check_script,
    construct_probe_input,
    define_conditions,
    generate_script,
    read_domain,
    resolve_hypothesis,
    run_probe,
    select_variables,
    test_evaluator as run_test_evaluator_tool,
)


def _session() -> LabratSessionState:
    runtime = load_toy_math_domain_runtime()
    session = LabratSessionState(
        session_id="session-1",
        domain_manifest=runtime.domain_manifest,
    )
    session.workflow_status.domain_status = "connected"
    return session


def test_tool_registry_contains_stage_three_planner_tools() -> None:
    assert sorted(TOOL_FUNCTIONS) == [
        "analyse_probe",
        "check_script",
        "construct_probe_input",
        "define_conditions",
        "generate_script",
        "read_domain",
        "resolve_hypothesis",
        "run_probe",
        "select_variables",
        "test_evaluator",
    ]


def test_read_domain_summarizes_manifest() -> None:
    session = _session()

    result = read_domain(session, {"reason": "start"})

    assert result["domain_id"] == "toy_math_domain"
    assert "presentation.wording" in result["variables"]
    assert "run_math_model" in result["functions"]


def test_resolve_hypothesis_maps_wording_hypothesis() -> None:
    session = _session()

    result = resolve_hypothesis(
        session,
        {"hypothesis": "Test whether word problem wording changes accuracy."},
    )

    assert result["status"] == "resolved"
    assert result["independent_variable"] == "presentation.wording"
    assert result["runner"] == "run_math_model"
    assert result["evaluator"] == "evaluate_exact_answer"


def test_resolve_hypothesis_proposes_alternatives_for_unsupported_hypothesis() -> None:
    session = _session()

    result = resolve_hypothesis(
        session,
        {"hypothesis": "Test emotional pressure."},
    )

    assert result["status"] == "unsupported"
    assert result["alternatives"] == [
        "Test whether presentation.wording changes exact-answer accuracy.",
        "Test whether presentation.answer_format changes format compliance.",
        "Test whether presentation.include_distractor changes exact-answer accuracy.",
    ]


def test_select_variables_uses_resolved_hypothesis() -> None:
    session = _session()
    session.active_hypothesis = "Test wording."
    session.latest_tool_results = [
        {
            "tool_name": "resolve_hypothesis",
            "status": "resolved",
            "independent_variable": "presentation.wording",
        }
    ]

    result = select_variables(session, {})

    assert result["independent_variable"] == "presentation.wording"
    assert "presentation.answer_format" in result["control_variables"]


def test_define_conditions_uses_allowed_values() -> None:
    session = _session()
    session.selected_variables = {
        "independent_variable": "presentation.wording",
        "control_variables": ["presentation.answer_format"],
    }

    result = define_conditions(session, {})

    assert result["status"] == "defined"
    assert result["conditions"] == [
        {
            "condition_id": "presentation.wording=plain",
            "values": {"presentation.wording": "plain"},
        },
        {
            "condition_id": "presentation.wording=word_problem",
            "values": {"presentation.wording": "word_problem"},
        },
    ]


def test_construct_probe_input_returns_toy_payload() -> None:
    session = _session()
    session.defined_conditions = [
        {
            "condition_id": "presentation.wording=plain",
            "values": {"presentation.wording": "plain"},
        }
    ]

    result = construct_probe_input(session, {})

    assert result["condition_id"] == "presentation.wording=plain"
    assert result["operation"] == {"a": 2, "b": 3, "operation": "add"}
    assert result["presentation"]["wording"] == "plain"


def test_run_probe_returns_synthetic_result_summary() -> None:
    session = _session()
    session.latest_tool_results = [
        {
            "tool_name": "construct_probe_input",
            "condition_id": "presentation.wording=plain",
            "operation": {"a": 2, "b": 3, "operation": "add"},
            "presentation": {
                "wording": "plain",
                "answer_format": "integer_only",
                "include_distractor": False,
            },
        }
    ]

    result = run_probe(session, {})

    assert result["status"] == "succeeded"
    assert result["condition_id"] == "presentation.wording=plain"
    assert result["raw_output"] == "5"
    assert result["synthetic"] is True


def test_analyse_probe_summarizes_probe_result() -> None:
    session = _session()
    session.probe_results = [{"condition_id": "c1", "raw_output": "5"}]

    result = analyse_probe(session, {})

    assert result["status"] == "completed"
    assert "c1" in result["summary"]


def test_test_evaluator_tool_adapts_first_observation_value() -> None:
    session = _session()
    session.probe_results = [
        {
            "condition_id": "presentation.wording=plain",
            "operation": {"a": 2, "b": 3, "operation": "add"},
            "presentation": {
                "wording": "plain",
                "answer_format": "integer_only",
                "include_distractor": False,
            },
            "raw_output": "5",
        }
    ]

    result = run_test_evaluator_tool(session, {"evaluator": "evaluate_exact_answer"})

    assert result["status"] == "scalar_ok"
    assert result["scalar_value"] is True


def test_generate_script_returns_stage_three_stub_script() -> None:
    session = _session()
    session.active_hypothesis = "Test wording."
    session.selected_variables = {"independent_variable": "presentation.wording"}
    session.defined_conditions = [
        {"condition_id": "plain", "values": {"presentation.wording": "plain"}},
        {
            "condition_id": "word_problem",
            "values": {"presentation.wording": "word_problem"},
        },
    ]

    result = generate_script(session, {})

    assert result["status"] == "generated"
    assert "trial_results = []" in result["script"]
    assert "observations = {}" in result["script"]


def test_check_script_passes_stub_script_with_required_variables() -> None:
    session = _session()
    session.generated_script = "trial_results = []\nobservations = {}\n"

    result = check_script(session, {})

    assert result == {"status": "passed", "issues": []}


def test_check_script_rejects_missing_required_variables() -> None:
    session = _session()
    session.generated_script = "x = 1\n"

    result = check_script(session, {})

    assert result["status"] == "failed"
    assert result["issues"] == [
        "script must assign trial_results",
        "script must assign observations",
    ]
```

- [ ] **Step 2: Run Planner tool tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_planner_tools.py -q
```

Expected: FAIL because `labrat_sk.planner_tools` does not exist.

- [ ] **Step 3: Implement deterministic Planner tools**

Create `labrat_sk/planner_tools.py`:

```python
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from toy_math_domain.models import ArithmeticOperation, MathModelResult, ProblemPresentation

from labrat_sk.models import LabratSessionState


ToolFunction = Callable[[LabratSessionState, dict[str, Any]], dict[str, Any]]


def _require_manifest(session: LabratSessionState):
    if session.domain_manifest is None:
        raise RuntimeError("domain manifest is unavailable")
    return session.domain_manifest


def _latest_result(session: LabratSessionState, tool_name: str) -> dict[str, Any]:
    for result in reversed(session.latest_tool_results):
        if result.get("tool_name") == tool_name:
            return result
    return {}


def read_domain(session: LabratSessionState, tool_input: dict[str, Any]) -> dict[str, Any]:
    manifest = _require_manifest(session)
    return {
        "domain_id": manifest.domain_id,
        "description": manifest.description,
        "variables": [variable.variable_id for variable in manifest.variables],
        "functions": [function.name for function in manifest.functions],
        "function_annotations": [
            annotation.function_name for annotation in manifest.function_annotations
        ],
        "reason": str(tool_input.get("reason", "")),
    }


def resolve_hypothesis(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    hypothesis = str(tool_input.get("hypothesis") or session.active_hypothesis)
    text = hypothesis.lower()
    if "word" in text or "wording" in text:
        return {
            "status": "resolved",
            "hypothesis": hypothesis,
            "independent_variable": "presentation.wording",
            "runner": "run_math_model",
            "evaluator": "evaluate_exact_answer",
            "mapped_terms": ["wording"],
            "unmapped_terms": [],
            "alternatives": [],
        }
    if "format" in text or "json" in text:
        return {
            "status": "resolved",
            "hypothesis": hypothesis,
            "independent_variable": "presentation.answer_format",
            "runner": "run_math_model",
            "evaluator": "evaluate_format_compliance",
            "mapped_terms": ["answer_format"],
            "unmapped_terms": [],
            "alternatives": [],
        }
    if "distractor" in text:
        return {
            "status": "resolved",
            "hypothesis": hypothesis,
            "independent_variable": "presentation.include_distractor",
            "runner": "run_math_model",
            "evaluator": "evaluate_exact_answer",
            "mapped_terms": ["include_distractor"],
            "unmapped_terms": [],
            "alternatives": [],
        }
    return {
        "status": "unsupported",
        "hypothesis": hypothesis,
        "independent_variable": "",
        "runner": "",
        "evaluator": "",
        "mapped_terms": [],
        "unmapped_terms": [hypothesis],
        "alternatives": [
            "Test whether presentation.wording changes exact-answer accuracy.",
            "Test whether presentation.answer_format changes format compliance.",
            "Test whether presentation.include_distractor changes exact-answer accuracy.",
        ],
    }


def select_variables(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    resolved = _latest_result(session, "resolve_hypothesis")
    independent = str(
        tool_input.get("independent_variable")
        or resolved.get("independent_variable")
        or "presentation.wording"
    )
    controls = [
        "operation.a",
        "operation.b",
        "operation.operation",
        "presentation.answer_format",
        "presentation.include_distractor",
    ]
    controls = [control for control in controls if control != independent]
    return {
        "status": "selected",
        "independent_variable": independent,
        "control_variables": controls,
    }


def define_conditions(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    independent = str(
        tool_input.get("independent_variable")
        or session.selected_variables.get("independent_variable")
        or "presentation.wording"
    )
    values_by_variable = {
        "presentation.wording": ["plain", "word_problem"],
        "presentation.answer_format": ["integer_only", "json"],
        "presentation.include_distractor": [False, True],
        "operation.operation": ["add", "subtract"],
    }
    values = values_by_variable.get(independent, ["low", "high"])
    return {
        "status": "defined",
        "conditions": [
            {
                "condition_id": f"{independent}={value}",
                "values": {independent: value},
            }
            for value in values[:2]
        ],
    }


def construct_probe_input(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    condition = (
        dict(tool_input.get("condition", {}))
        if isinstance(tool_input.get("condition"), dict)
        else (session.defined_conditions[0] if session.defined_conditions else {})
    )
    values = condition.get("values", {})
    wording = values.get("presentation.wording", "plain")
    return {
        "condition_id": condition.get("condition_id", "probe"),
        "operation": {"a": 2, "b": 3, "operation": "add"},
        "presentation": {
            "wording": wording,
            "answer_format": "integer_only",
            "include_distractor": False,
        },
        "runner": "run_math_model",
    }


def run_probe(session: LabratSessionState, tool_input: dict[str, Any]) -> dict[str, Any]:
    probe_input = _latest_result(session, "construct_probe_input") or tool_input
    return {
        "status": "succeeded",
        "condition_id": probe_input.get("condition_id", "probe"),
        "operation": probe_input.get("operation"),
        "presentation": probe_input.get("presentation"),
        "raw_output": "5",
        "success": True,
        "synthetic": True,
    }


def analyse_probe(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    result = session.probe_results[-1] if session.probe_results else {}
    condition_id = result.get("condition_id", "unknown condition")
    return {
        "status": "completed",
        "summary": f"Probe for {condition_id} returned {result.get('raw_output', 'no output')}.",
    }


def test_evaluator(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    from toy_math_domain.evaluators import evaluate_exact_answer, evaluate_format_compliance

    probe = session.probe_results[-1] if session.probe_results else run_probe(session, {})
    operation = ArithmeticOperation.model_validate(probe["operation"])
    presentation = ProblemPresentation.model_validate(probe["presentation"])
    result = MathModelResult(
        operation=operation,
        presentation=presentation,
        model="synthetic-probe",
        prompt="synthetic probe",
        raw_output=str(probe["raw_output"]),
        success=True,
    )
    evaluator_name = str(tool_input.get("evaluator", "evaluate_exact_answer"))
    observations = (
        evaluate_format_compliance(result)
        if evaluator_name == "evaluate_format_compliance"
        else evaluate_exact_answer(result)
    )
    scalar_value = observations[0].value if observations else None
    status = "scalar_ok" if isinstance(scalar_value, bool | int | float) else "scalar_invalid"
    return {
        "status": status,
        "evaluator": evaluator_name,
        "observation": observations[0].model_dump(mode="json") if observations else None,
        "scalar_value": scalar_value,
    }


def generate_script(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    script = """trial_results = []
observations = {}

# Stage 3 stub script. Real script execution is added in Stage 4.
"""
    return {
        "status": "generated",
        "script": script,
    }


def check_script(
    session: LabratSessionState,
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    script = str(tool_input.get("script") or session.generated_script)
    issues: list[str] = []
    if "trial_results" not in script:
        issues.append("script must assign trial_results")
    if "observations" not in script:
        issues.append("script must assign observations")
    return {"status": "failed", "issues": issues} if issues else {"status": "passed", "issues": []}


TOOL_FUNCTIONS: dict[str, ToolFunction] = {
    "read_domain": read_domain,
    "resolve_hypothesis": resolve_hypothesis,
    "select_variables": select_variables,
    "define_conditions": define_conditions,
    "construct_probe_input": construct_probe_input,
    "run_probe": run_probe,
    "analyse_probe": analyse_probe,
    "test_evaluator": test_evaluator,
    "generate_script": generate_script,
    "check_script": check_script,
}
```

- [ ] **Step 4: Run Planner tool tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_planner_tools.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit Planner tools**

Run:

```powershell
git add labrat_sk\planner_tools.py tests\labrat_sk\test_planner_tools.py
git commit -m "feat: add labrat stage three planner tools"
```

Expected: commit includes only those two paths.

---

### Task 5: Add LangGraph Planner Workflow

**Files:**
- Create: `labrat_sk/graph.py`
- Create: `tests/labrat_sk/test_graph.py`

- [ ] **Step 1: Write failing graph tests**

Create `tests/labrat_sk/test_graph.py`:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from labrat_sk.graph import build_labrat_graph
from labrat_sk.models import (
    LabratSessionState,
    PlannerDecision,
    PlannerToolCall,
    PlannerToolName,
    WorkflowCommand,
)


class FakePlannerClient:
    def __init__(self, decisions: Sequence[PlannerDecision]) -> None:
        self.decisions = list(decisions)
        self.calls: list[tuple[WorkflowCommand, list[PlannerToolName]]] = []

    async def adecide(
        self,
        *,
        session: LabratSessionState,
        command: WorkflowCommand,
        available_tools: Sequence[PlannerToolName],
        config: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        self.calls.append((command, list(available_tools)))
        if not self.decisions:
            return PlannerDecision(kind="message", content="No more decisions.")
        return self.decisions.pop(0)


def test_graph_records_chat_message_and_planner_response() -> None:
    client = FakePlannerClient(
        [PlannerDecision(kind="message", content="Please provide a hypothesis.")]
    )
    graph = build_labrat_graph(planner_client=client)
    session = LabratSessionState(session_id="session-1")

    result = graph.invoke(
        {
            "session": session,
            "command": WorkflowCommand(kind="chat", content="hello"),
        }
    )

    next_session = result["session"]
    assert next_session.chat_messages[-2].role == "user"
    assert next_session.chat_messages[-2].content == "hello"
    assert next_session.chat_messages[-1].content == "Please provide a hypothesis."
    assert next_session.turn_index == 1


def test_graph_dispatches_allowed_tool_and_stores_result() -> None:
    client = FakePlannerClient(
        [
            PlannerDecision(
                kind="tool_call",
                tool_call=PlannerToolCall(
                    tool_name="read_domain",
                    tool_input={"reason": "start"},
                ),
            )
        ]
    )
    graph = build_labrat_graph(planner_client=client)
    session = LabratSessionState(session_id="session-1")

    result = graph.invoke(
        {
            "session": session,
            "command": WorkflowCommand(kind="chat", content="read domain"),
        }
    )

    next_session = result["session"]
    assert next_session.domain_manifest is not None
    assert next_session.workflow_status.domain_status == "connected"
    assert next_session.latest_tool_results[-1]["tool_name"] == "read_domain"
    assert next_session.tool_events[-1].phase == "completed"
    assert next_session.chat_messages[-1].kind == "tool_event"


def test_graph_blocks_unknown_or_unavailable_tool() -> None:
    client = FakePlannerClient(
        [
            PlannerDecision(
                kind="tool_call",
                tool_call=PlannerToolCall(
                    tool_name="generate_script",
                    tool_input={},
                ),
            )
        ]
    )
    graph = build_labrat_graph(planner_client=client)
    session = LabratSessionState(session_id="session-1")

    result = graph.invoke(
        {
            "session": session,
            "command": WorkflowCommand(kind="chat", content="generate now"),
        }
    )

    next_session = result["session"]
    assert next_session.tool_events[-1].phase == "blocked"
    assert "not currently allowed" in next_session.tool_events[-1].message


def test_graph_user_command_execute_uses_stub_node() -> None:
    client = FakePlannerClient([])
    graph = build_labrat_graph(planner_client=client)
    session = LabratSessionState(session_id="session-1")

    result = graph.invoke(
        {
            "session": session,
            "command": WorkflowCommand(kind="execute"),
        }
    )

    next_session = result["session"]
    assert next_session.workflow_status.execution_status == "failed"
    assert next_session.chat_messages[-1].kind == "error"
    assert "not implemented in Stage 3" in next_session.chat_messages[-1].content
```

- [ ] **Step 2: Run graph tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_graph.py -q
```

Expected: FAIL because `labrat_sk.graph` does not exist.

- [ ] **Step 3: Implement graph**

Create `labrat_sk/graph.py`:

```python
from __future__ import annotations

import asyncio
from typing import Any, NotRequired, Protocol, Sequence, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    LabratChatMessage,
    LabratSessionState,
    LabratToolEvent,
    PlannerDecision,
    PlannerToolName,
    WorkflowCommand,
)
from labrat_sk.planner_tools import TOOL_FUNCTIONS


class PlannerClient(Protocol):
    async def adecide(
        self,
        *,
        session: LabratSessionState,
        command: WorkflowCommand,
        available_tools: Sequence[PlannerToolName],
        config: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        ...


class LabratGraphState(TypedDict):
    session: LabratSessionState
    command: WorkflowCommand
    planner_decision: NotRequired[PlannerDecision]
    available_tools: NotRequired[list[PlannerToolName]]
    config: NotRequired[dict[str, Any]]


def _append_message(
    session: LabratSessionState,
    *,
    role: str,
    kind: str,
    content: str,
    payload: dict[str, Any] | None = None,
) -> None:
    session.chat_messages.append(
        LabratChatMessage(
            role=role,  # type: ignore[arg-type]
            kind=kind,  # type: ignore[arg-type]
            content=content,
            payload=payload or {},
        )
    )


def _append_event(
    session: LabratSessionState,
    *,
    tool_name: str,
    phase: str,
    message: str,
    payload: dict[str, Any] | None = None,
) -> None:
    event = LabratToolEvent(
        event_id=str(uuid4()),
        tool_name=tool_name,
        phase=phase,  # type: ignore[arg-type]
        message=message,
        payload=payload or {},
    )
    session.tool_events.append(event)
    _append_message(
        session,
        role="tool",
        kind="tool_event",
        content=f"{phase}: {message}",
        payload=event.model_dump(mode="json"),
    )


def _allowed_tools(session: LabratSessionState) -> list[PlannerToolName]:
    status = session.workflow_status
    allowed: list[PlannerToolName] = ["read_domain", "resolve_hypothesis"]
    if status.hypothesis_status == "resolved":
        allowed.append("select_variables")
    if status.variable_status == "selected":
        allowed.append("define_conditions")
    if status.condition_status == "defined":
        allowed.extend(["construct_probe_input", "run_probe", "analyse_probe"])
    if status.probe_status == "succeeded":
        allowed.append("test_evaluator")
    if (
        status.hypothesis_status == "resolved"
        and status.variable_status == "selected"
        and status.condition_status == "defined"
        and status.probe_status == "succeeded"
        and status.evaluator_status == "scalar_ok"
    ):
        allowed.append("generate_script")
    if status.script_status == "generated":
        allowed.append("check_script")
    return allowed


def _ensure_domain_loaded(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    if session.domain_manifest is None:
        runtime = load_toy_math_domain_runtime()
        session.domain_manifest = runtime.domain_manifest
        session.workflow_status.domain_status = "connected"
    return {"session": session}


def _record_user_input(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    command = state["command"]
    if command.kind == "chat" and command.content:
        session.active_hypothesis = command.content
        if session.workflow_status.hypothesis_status == "empty":
            session.workflow_status.hypothesis_status = "unresolved"
        _append_message(session, role="user", kind="text", content=command.content)
    return {"session": session}


def _route_command(state: LabratGraphState) -> str:
    command = state["command"]
    if command.kind == "execute":
        return "execute_checked_script_stub"
    if command.kind == "calculate_statistics":
        return "calculate_statistics_stub"
    if command.kind == "generate_report":
        return "generate_report_stub"
    return "planner_chat"


def _planner_chat_factory(planner_client: PlannerClient):
    async def _planner_chat(state: LabratGraphState) -> LabratGraphState:
        session = state["session"].model_copy(deep=True)
        available_tools = _allowed_tools(session)
        decision = await planner_client.adecide(
            session=session,
            command=state["command"],
            available_tools=available_tools,
            config=state.get("config"),
        )
        return {
            "session": session,
            "planner_decision": decision,
            "available_tools": available_tools,
        }

    def _planner_chat_sync(state: LabratGraphState) -> LabratGraphState:
        return asyncio.run(_planner_chat(state))

    return _planner_chat_sync


def _route_planner_decision(state: LabratGraphState) -> str:
    decision = state["planner_decision"]
    if decision.kind == "tool_call":
        return "dispatch_tool"
    return "store_planner_message"


def _store_planner_message(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    decision = state["planner_decision"]
    kind = "text" if decision.kind == "message" else "text"
    _append_message(session, role="assistant", kind=kind, content=decision.content)
    session.turn_index += 1
    return {"session": session}


def _dispatch_tool(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    decision = state["planner_decision"]
    if decision.tool_call is None:
        _append_event(
            session,
            tool_name="unknown",
            phase="blocked",
            message="Planner requested a tool call without tool details.",
        )
        session.turn_index += 1
        return {"session": session}

    tool_call = decision.tool_call
    allowed_tools = state.get("available_tools", [])
    if tool_call.tool_name not in allowed_tools:
        _append_event(
            session,
            tool_name=tool_call.tool_name,
            phase="blocked",
            message=f"Tool {tool_call.tool_name} is not currently allowed.",
        )
        session.turn_index += 1
        return {"session": session}

    _append_event(
        session,
        tool_name=tool_call.tool_name,
        phase="started",
        message=f"Running {tool_call.tool_name}.",
    )
    result = TOOL_FUNCTIONS[tool_call.tool_name](session, tool_call.tool_input)
    result = {"tool_name": tool_call.tool_name, **result}
    _apply_tool_result(session, tool_call.tool_name, result)
    session.latest_tool_results.append(result)
    _append_event(
        session,
        tool_name=tool_call.tool_name,
        phase="completed",
        message=f"{tool_call.tool_name} completed.",
        payload=result,
    )
    session.turn_index += 1
    return {"session": session}


def _apply_tool_result(
    session: LabratSessionState,
    tool_name: str,
    result: dict[str, Any],
) -> None:
    status = session.workflow_status
    if tool_name == "resolve_hypothesis":
        if result["status"] == "resolved":
            session.workflow_status.hypothesis_status = "resolved"
        elif result["status"] == "unsupported":
            session.workflow_status.hypothesis_status = "needs_user_clarification"
    elif tool_name == "select_variables":
        session.selected_variables = {
            "independent_variable": result["independent_variable"],
            "control_variables": result["control_variables"],
        }
        status.variable_status = "selected"
    elif tool_name == "define_conditions":
        session.defined_conditions = list(result["conditions"])
        status.condition_status = "defined"
    elif tool_name == "run_probe":
        session.probe_results.append(result)
        status.probe_status = "succeeded" if result["status"] == "succeeded" else "failed"
        status.probe_call_count += 1
    elif tool_name == "test_evaluator":
        session.evaluator_test_results.append(result)
        status.evaluator_status = result["status"]
    elif tool_name == "generate_script":
        session.generated_script = str(result["script"])
        status.script_status = "generated"
        status.script_generation_attempts += 1
    elif tool_name == "check_script":
        if result["status"] == "passed":
            status.script_status = "checked"
        else:
            status.script_status = "check_failed"
            session.checker_feedback.append(result)
            status.checker_feedback_count += 1


def _execute_checked_script_stub(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    session.workflow_status.execution_status = "failed"
    _append_message(
        session,
        role="assistant",
        kind="error",
        content="Checked-script execution is not implemented in Stage 3.",
    )
    session.turn_index += 1
    return {"session": session}


def _calculate_statistics_stub(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    session.workflow_status.statistics_status = "failed"
    _append_message(
        session,
        role="assistant",
        kind="error",
        content="Statistics calculation is not implemented in Stage 3.",
    )
    session.turn_index += 1
    return {"session": session}


def _generate_report_stub(state: LabratGraphState) -> LabratGraphState:
    session = state["session"].model_copy(deep=True)
    session.workflow_status.report_status = "failed"
    _append_message(
        session,
        role="assistant",
        kind="error",
        content="Analyser report generation is not implemented in Stage 3.",
    )
    session.turn_index += 1
    return {"session": session}


def build_labrat_graph(*, planner_client: PlannerClient):
    graph = StateGraph(LabratGraphState)
    graph.add_node("ensure_domain_loaded", _ensure_domain_loaded)
    graph.add_node("record_user_input", _record_user_input)
    graph.add_node("planner_chat", _planner_chat_factory(planner_client))
    graph.add_node("store_planner_message", _store_planner_message)
    graph.add_node("dispatch_tool", _dispatch_tool)
    graph.add_node("execute_checked_script_stub", _execute_checked_script_stub)
    graph.add_node("calculate_statistics_stub", _calculate_statistics_stub)
    graph.add_node("generate_report_stub", _generate_report_stub)

    graph.add_edge(START, "ensure_domain_loaded")
    graph.add_edge("ensure_domain_loaded", "record_user_input")
    graph.add_conditional_edges(
        "record_user_input",
        _route_command,
        {
            "planner_chat": "planner_chat",
            "execute_checked_script_stub": "execute_checked_script_stub",
            "calculate_statistics_stub": "calculate_statistics_stub",
            "generate_report_stub": "generate_report_stub",
        },
    )
    graph.add_conditional_edges(
        "planner_chat",
        _route_planner_decision,
        {
            "dispatch_tool": "dispatch_tool",
            "store_planner_message": "store_planner_message",
        },
    )
    graph.add_edge("store_planner_message", END)
    graph.add_edge("dispatch_tool", END)
    graph.add_edge("execute_checked_script_stub", END)
    graph.add_edge("calculate_statistics_stub", END)
    graph.add_edge("generate_report_stub", END)
    return graph.compile()
```

- [ ] **Step 4: Run graph tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_graph.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit graph**

Run:

```powershell
git add labrat_sk\graph.py tests\labrat_sk\test_graph.py
git commit -m "feat: add labrat planner graph"
```

Expected: commit includes only those two paths.

---

### Task 6: Add Workflow Public API

**Files:**
- Create: `labrat_sk/workflow.py`
- Create: `tests/labrat_sk/test_workflow.py`

- [ ] **Step 1: Write failing workflow tests**

Create `tests/labrat_sk/test_workflow.py`:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from labrat_sk.models import (
    LabratSessionState,
    PlannerDecision,
    PlannerToolName,
    WorkflowCommand,
)
from labrat_sk.workflow import (
    create_initial_session,
    run_workflow_action,
    send_chat_message,
)


class FakePlannerClient:
    async def adecide(
        self,
        *,
        session: LabratSessionState,
        command: WorkflowCommand,
        available_tools: Sequence[PlannerToolName],
        config: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        return PlannerDecision(kind="message", content=f"handled {command.kind}")


def test_create_initial_session_sets_session_id_and_domain_status() -> None:
    session = create_initial_session(session_id="session-1")

    assert session.session_id == "session-1"
    assert session.workflow_status.domain_status == "connected"
    assert session.domain_manifest is not None


def test_send_chat_message_invokes_graph_and_returns_updated_session() -> None:
    session = create_initial_session(session_id="session-1")

    next_session = send_chat_message(
        session,
        "Does wording matter?",
        planner_client=FakePlannerClient(),
    )

    assert next_session.chat_messages[-2].content == "Does wording matter?"
    assert next_session.chat_messages[-1].content == "handled chat"


def test_run_workflow_action_routes_generate_script_command() -> None:
    session = create_initial_session(session_id="session-1")

    next_session = run_workflow_action(
        session,
        "generate_script",
        planner_client=FakePlannerClient(),
    )

    assert next_session.chat_messages[-1].content == "handled generate_script"
```

- [ ] **Step 2: Run workflow tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: FAIL because `labrat_sk.workflow` does not exist.

- [ ] **Step 3: Implement workflow API**

Create `labrat_sk/workflow.py`:

```python
from __future__ import annotations

from typing import Any
from uuid import uuid4

from char_lab.config import load_settings
from char_lab.llm.client import build_chat_model

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.graph import PlannerClient, build_labrat_graph
from labrat_sk.models import LabratSessionState, WorkflowCommand, WorkflowCommandKind
from labrat_sk.planner import AsyncChatPlannerClient
from labrat_sk.settings import LabratSettings, load_labrat_settings
from labrat_sk.tracing import build_runnable_config


def create_initial_session(session_id: str | None = None) -> LabratSessionState:
    runtime = load_toy_math_domain_runtime()
    session = LabratSessionState(
        session_id=session_id or str(uuid4()),
        domain_manifest=runtime.domain_manifest,
    )
    session.workflow_status.domain_status = "connected"
    return session


def _default_planner_client(settings: LabratSettings) -> PlannerClient:
    char_settings = load_settings()
    chat_model = build_chat_model(
        settings=char_settings,
        llm_settings=settings.planner,
    )
    if settings.planner.prompt_path is None:
        raise RuntimeError("Labrat planner prompt path unavailable")
    return AsyncChatPlannerClient(
        chat_model=chat_model,
        settings=settings,
        prompt_path=settings.planner.prompt_path,
    )


def _invoke_graph(
    *,
    session: LabratSessionState,
    command: WorkflowCommand,
    planner_client: PlannerClient | None,
    settings: LabratSettings | None,
) -> LabratSessionState:
    resolved_settings = settings or load_labrat_settings()
    resolved_client = planner_client or _default_planner_client(resolved_settings)
    graph = build_labrat_graph(planner_client=resolved_client)
    result = graph.invoke(
        {
            "session": session,
            "command": command,
            "config": build_runnable_config(
                settings=resolved_settings,
                session=session,
                command=command,
            ),
        }
    )
    next_session = result["session"]
    if not isinstance(next_session, LabratSessionState):
        raise RuntimeError("Labrat graph did not return LabratSessionState")
    return next_session


def send_chat_message(
    session: LabratSessionState,
    content: str,
    *,
    planner_client: PlannerClient | None = None,
    settings: LabratSettings | None = None,
) -> LabratSessionState:
    return _invoke_graph(
        session=session,
        command=WorkflowCommand(kind="chat", content=content),
        planner_client=planner_client,
        settings=settings,
    )


def run_workflow_action(
    session: LabratSessionState,
    action: WorkflowCommandKind,
    *,
    planner_client: PlannerClient | None = None,
    settings: LabratSettings | None = None,
) -> LabratSessionState:
    return _invoke_graph(
        session=session,
        command=WorkflowCommand(kind=action),
        planner_client=planner_client,
        settings=settings,
    )
```

- [ ] **Step 4: Run workflow tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit workflow API**

Run:

```powershell
git add labrat_sk\workflow.py tests\labrat_sk\test_workflow.py
git commit -m "feat: add labrat workflow api"
```

Expected: commit includes only those two paths.

---

### Task 7: Connect Streamlit To Workflow State

**Files:**
- Modify: `labrat_streamlit/state.py`
- Modify: `labrat_streamlit/components.py`
- Modify: `labrat_streamlit/app.py`
- Modify: `tests/labrat_streamlit/test_state.py`
- Modify: `tests/labrat_streamlit/test_components.py`
- Modify: `tests/labrat_streamlit/test_app.py`

- [ ] **Step 1: Add failing state tests**

Modify `tests/labrat_streamlit/test_state.py`.

Add imports:

```python
from labrat_sk.models import LabratSessionState
```

Add tests:

```python
def test_initialize_state_sets_empty_labrat_session_slot() -> None:
    session_state: dict[str, object] = {}

    state.initialize_state(session_state)

    assert session_state[state.LABRAT_SESSION_KEY] == {}


def test_store_labrat_session_updates_status_keys() -> None:
    session_state: dict[str, object] = {}
    session = LabratSessionState(session_id="session-1")
    session.workflow_status.domain_status = "connected"
    session.workflow_status.script_status = "checked"
    session.workflow_status.execution_status = "failed"
    session.workflow_status.statistics_status = "not_calculated"
    session.workflow_status.report_status = "not_generated"

    state.store_labrat_session(session_state, session)

    assert session_state[state.LABRAT_SESSION_KEY]["session_id"] == "session-1"
    assert session_state[state.DOMAIN_STATUS_KEY] == "connected"
    assert session_state[state.SCRIPT_STATUS_KEY] == "checked"
    assert session_state[state.EXECUTION_STATUS_KEY] == "failed"
```

- [ ] **Step 2: Add failing component tests**

Modify `tests/labrat_streamlit/test_components.py`.

Add test:

```python
def test_chat_message_markdown_labels_tool_event() -> None:
    markdown = chat_message_markdown(
        {
            "role": "tool",
            "kind": "tool_event",
            "content": "completed: read_domain completed.",
        }
    )

    assert markdown == "**Tool** `tool_event`\n\ncompleted: read_domain completed."
```

- [ ] **Step 3: Add failing app routing tests**

Modify `tests/labrat_streamlit/test_app.py`.

Add:

```python
from labrat_sk.models import LabratSessionState
```

Append tests:

```python
def test_handle_chat_input_uses_workflow(monkeypatch) -> None:
    session_state: dict[str, Any] = {
        state.LABRAT_SESSION_KEY: LabratSessionState(
            session_id="session-1"
        ).model_dump(mode="json")
    }
    calls: list[str] = []

    def fake_send_chat_message(session: LabratSessionState, content: str) -> LabratSessionState:
        calls.append(content)
        session.chat_messages.append(
            app.LabratChatMessage(
                role="assistant",
                kind="text",
                content="handled",
            )
        )
        return session

    @contextmanager
    def fake_container(**_kwargs: object) -> Iterator[None]:
        yield

    @contextmanager
    def fake_spinner(_label: str) -> Iterator[None]:
        yield

    monkeypatch.setattr(app.st, "container", fake_container)
    monkeypatch.setattr(app.st, "chat_input", lambda *_args, **_kwargs: "hello")
    monkeypatch.setattr(app.st, "spinner", fake_spinner)
    monkeypatch.setattr(app.st, "rerun", lambda: None)
    monkeypatch.setattr(app, "send_chat_message", fake_send_chat_message)

    app._handle_chat_input(session_state)

    assert calls == ["hello"]
    assert session_state[state.LABRAT_SESSION_KEY]["chat_messages"][-1]["content"] == "handled"


def test_render_chat_reads_labrat_session_messages(monkeypatch) -> None:
    markdown_values: list[str] = []

    @contextmanager
    def fake_container(**_kwargs: object) -> Iterator[None]:
        yield

    @contextmanager
    def fake_chat_message(_role: str) -> Iterator[None]:
        yield

    session = LabratSessionState(session_id="session-1")
    session.chat_messages.append(
        app.LabratChatMessage(role="assistant", kind="text", content="From workflow.")
    )

    monkeypatch.setattr(app.st, "subheader", lambda _label: None)
    monkeypatch.setattr(app.st, "container", fake_container)
    monkeypatch.setattr(app.st, "chat_message", fake_chat_message)
    monkeypatch.setattr(app.st, "markdown", markdown_values.append)
    monkeypatch.setattr(app.st, "error", lambda _message: None)

    app._render_chat({state.LABRAT_SESSION_KEY: session.model_dump(mode="json")})

    assert markdown_values == ["**Assistant**\n\nFrom workflow."]
```

- [ ] **Step 4: Run Streamlit tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_streamlit -q
```

Expected: FAIL because `LABRAT_SESSION_KEY`, `store_labrat_session`, and workflow-backed app calls do not exist yet.

- [ ] **Step 5: Implement Streamlit state helpers**

Modify `labrat_streamlit/state.py`.

Add import:

```python
from labrat_sk.models import LabratSessionState
```

Add key:

```python
LABRAT_SESSION_KEY = "labrat_session"
```

Add to `initialize_state`:

```python
session_state.setdefault(LABRAT_SESSION_KEY, {})
```

Add helper:

```python
def load_labrat_session(session_state: dict[str, Any]) -> LabratSessionState | None:
    raw_session = session_state.get(LABRAT_SESSION_KEY, {})
    if not isinstance(raw_session, dict) or not raw_session:
        return None
    return LabratSessionState.model_validate(raw_session)


def store_labrat_session(
    session_state: dict[str, Any],
    labrat_session: LabratSessionState,
) -> None:
    session_state[LABRAT_SESSION_KEY] = labrat_session.model_dump(mode="json")
    status = labrat_session.workflow_status
    session_state[DOMAIN_STATUS_KEY] = status.domain_status
    session_state[SCRIPT_STATUS_KEY] = status.script_status
    session_state[EXECUTION_STATUS_KEY] = status.execution_status
    session_state[STATISTICS_STATUS_KEY] = status.statistics_status
    session_state[REPORT_STATUS_KEY] = status.report_status
    if labrat_session.domain_manifest is not None:
        session_state[DOMAIN_MANIFEST_KEY] = labrat_session.domain_manifest.model_dump(
            mode="json"
        )
```

Keep `handle_shell_chat_input` and `handle_shell_action` until app tests are migrated, then remove them only if no tests or app code use them.

- [ ] **Step 6: Update Streamlit app imports and session bootstrap**

Modify `labrat_streamlit/app.py`.

Add imports:

```python
from labrat_sk.models import LabratChatMessage, LabratSessionState  # noqa: E402
from labrat_sk.workflow import (  # noqa: E402
    create_initial_session,
    run_workflow_action as run_labrat_workflow_action,
    send_chat_message,
)
```

Update `main()` after `_connect_domain_runtime(session_state)`:

```python
_ensure_labrat_session(session_state)
```

Add helper:

```python
def _ensure_labrat_session(session_state: dict[str, Any]) -> LabratSessionState:
    existing = state.load_labrat_session(session_state)
    if existing is not None:
        return existing
    labrat_session = create_initial_session()
    state.store_labrat_session(session_state, labrat_session)
    return labrat_session
```

- [ ] **Step 7: Update chat rendering**

Modify `_render_chat` in `labrat_streamlit/app.py`.

Replace:

```python
messages = session_state.get(state.CHAT_MESSAGES_KEY, [])
```

with:

```python
labrat_session = state.load_labrat_session(session_state)
messages = (
    [message.model_dump(mode="json") for message in labrat_session.chat_messages]
    if labrat_session is not None
    else session_state.get(state.CHAT_MESSAGES_KEY, [])
)
```

Keep the existing rendering loop and error handling.

- [ ] **Step 8: Update chat input and action handlers**

Modify `_handle_chat_input`:

```python
def _handle_chat_input(session_state: dict[str, Any]) -> None:
    with st.container(key="labrat_chat_input_panel"):
        prompt = st.chat_input(
            "Hello. I am your Laborant bot helper. Right now I am in an MVP mode.",
            key="labrat_planner_chat_input",
        )
    if not prompt:
        return

    def action() -> None:
        labrat_session = _ensure_labrat_session(session_state)
        next_session = send_chat_message(labrat_session, prompt)
        state.store_labrat_session(session_state, next_session)

    _run_workflow_action(blocking_label_for_action("chat"), action)
    st.rerun()
```

Modify `_render_actions` button action:

```python
def action_runner(action: str = action) -> None:
    labrat_session = _ensure_labrat_session(session_state)
    next_session = run_labrat_workflow_action(labrat_session, action)
    state.store_labrat_session(session_state, next_session)

_run_workflow_action(blocking_label_for_action(action), action_runner)
```

- [ ] **Step 9: Run Streamlit tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_streamlit -q
```

Expected: PASS.

- [ ] **Step 10: Run Streamlit smoke test**

Run:

```powershell
@'
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path("labrat_streamlit/app.py")), default_timeout=15)
app.run()
assert not app.exception, app.exception
assert ("Domain", "connected") in [(metric.label, metric.value) for metric in app.metric]
print("stage 3 streamlit smoke passed")
'@ | .venv\Scripts\python -
```

Expected output includes:

```text
stage 3 streamlit smoke passed
```

- [ ] **Step 11: Commit Streamlit workflow integration**

Run:

```powershell
git add labrat_streamlit\state.py labrat_streamlit\components.py labrat_streamlit\app.py tests\labrat_streamlit\test_state.py tests\labrat_streamlit\test_components.py tests\labrat_streamlit\test_app.py
git commit -m "feat: connect labrat streamlit to workflow"
```

Expected: commit includes only those six paths.

---

### Task 8: Final Stage 3 Verification

**Files:**
- Modify only files from Tasks 1-7 if verification finds issues.

- [ ] **Step 1: Run Stage 3 Labrat backend tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk -q
```

Expected: PASS.

- [ ] **Step 2: Run Labrat Streamlit tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_streamlit -q
```

Expected: PASS.

- [ ] **Step 3: Run adjacent toy and Streamlit tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\toy_math_domain tests\streamlit -q
```

Expected: PASS.

- [ ] **Step 4: Run formatting check for touched code**

Run:

```powershell
.venv\Scripts\python -m ruff format --check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit prompts\labrat_planner_stage3.md
```

Expected: PASS. If Markdown path is ignored or unsupported by Ruff in this environment, rerun without the prompt path:

```powershell
.venv\Scripts\python -m ruff format --check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit
```

- [ ] **Step 5: Run Ruff lint for touched Python code**

Run:

```powershell
.venv\Scripts\python -m ruff check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit
```

Expected: PASS.

- [ ] **Step 6: Run project type check**

Run:

```powershell
.venv\Scripts\python -m pyright
```

Expected: PASS.

- [ ] **Step 7: Confirm out-of-scope modules were not created**

Run:

```powershell
Test-Path labrat_sk\script_runner.py
Test-Path labrat_sk\statistics.py
Test-Path labrat_sk\analyser.py
```

Expected:

```text
False
False
False
```

- [ ] **Step 8: Commit verification fixes if needed**

If Steps 1-7 required fixes, run:

```powershell
git add labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit prompts\labrat_planner_stage3.md
git commit -m "fix: verify labrat stage three planner graph"
```

If no files changed, skip this commit.

---

## Stage 3 Review Checkpoint

Stop after Stage 3. The user should review:

- `prompts/labrat_planner_stage3.md`
- `labrat_sk/models.py`
- `labrat_sk/settings.py`
- `labrat_sk/tracing.py`
- `labrat_sk/planner.py`
- `labrat_sk/planner_tools.py`
- `labrat_sk/graph.py`
- `labrat_sk/workflow.py`
- `labrat_streamlit/app.py`
- `labrat_streamlit/state.py`
- `labrat_streamlit/components.py`
- `tests/labrat_sk/`
- relevant `tests/labrat_streamlit/` changes

Manual review goals:

- Confirm `LabratSessionState` contains the right Stage 3 status and context fields.
- Confirm the Planner prompt receives all current state blocks and has a strict JSON output contract.
- Confirm Planner tools are visible as chat events.
- Confirm `execute`, `calculate_statistics`, and `generate_report` are explicit stubs.
- Confirm Streamlit only calls `labrat_sk.workflow` and does not own backend state transitions.

Do not proceed to Stage 4 restricted script execution until this graph/workflow boundary is reviewed and approved.
