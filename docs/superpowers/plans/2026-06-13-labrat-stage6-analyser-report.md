# Labrat Stage 6 Analyser Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight real analyser report path that runs one focused LLM call after successful script execution, stores the report, and renders it in chat.

**Architecture:** Add `labrat_sk.analyser` as a small backend boundary separate from the Planner graph. The workflow validates report preconditions, calls the analyser with compressed execution context, stores `ReportResult`, and appends a Markdown report chat message. Streamlit remains thin and only renders report status/messages from session state.

**Tech Stack:** Python 3.13, Pydantic v2, LangChain core messages, existing `char_lab` LLM client helpers, Streamlit, pytest, ruff, pyright.

---

## Scope Check

This plan implements only the Stage 6 analyser/report slice described in
`docs/superpowers/specs/2026-06-12-labrat-stage6-analyser-report-design.md`.

In scope:

- `ReportResult` model and `LabratSessionState.latest_report`.
- `LabratSettings.analyser_llm` with prompt path `prompts/labrat_analyser.md`.
- A focused analyser module with compressed input and fake-chat-testable LLM boundary.
- `generate_report` workflow command backed by the analyser.
- Streamlit report status and Markdown chat rendering.

Out of scope:

- Stage 5 static checker hardening.
- Report persistence or run history.
- Planner tool changes.
- Analyser feedback loops or second-pass critique.
- Sending generated script code to the analyser.

## File Structure

Create:

- `labrat_sk/analyser.py`
  - Builds compressed analyser input.
  - Renders `prompts/labrat_analyser.md`.
  - Calls a normal chat model without tool binding.
  - Returns `ReportResult`.
- `prompts/labrat_analyser.md`
  - Tight scientific report prompt.
- `tests/labrat_sk/test_analyser.py`
  - Unit tests for prompt input, prompt rendering, fake chat success, and fake chat failure.

Modify:

- `labrat_sk/models.py`
  - Add chat kind `report`.
  - Add `ReportResult`.
  - Add `LabratSessionState.latest_report`.
- `labrat_sk/settings.py`
  - Add separate `analyser_llm`.
  - Load optional `settings.json` section `labrat.analyser`.
- `labrat_sk/workflow.py`
  - Replace report stub with analyser-backed flow.
  - Add injectable analyser client for tests.
- `labrat_streamlit/components.py`
  - Report status becomes `generated` when `latest_report.success is True`.
- `tests/labrat_sk/test_workflow_models.py`
- `tests/labrat_sk/test_settings.py`
- `tests/labrat_sk/test_workflow.py`
- `tests/labrat_streamlit/test_components.py`
- `tests/labrat_streamlit/test_app.py`

---

## Task 1: Add Report Models And Analyser Settings

**Files:**
- Modify: `labrat_sk/models.py`
- Modify: `labrat_sk/settings.py`
- Test: `tests/labrat_sk/test_workflow_models.py`
- Test: `tests/labrat_sk/test_settings.py`

- [ ] **Step 1: Write failing model tests**

Update the import list in `tests/labrat_sk/test_workflow_models.py` to include `ReportResult`.

Add this test:

```python
def test_report_result_records_content_and_session_slot() -> None:
    result = ReportResult(
        success=True,
        content="## Verdict\nSupported, with limitations.",
        input_summary={
            "hypothesis": "Word problems reduce exact-answer rate.",
            "statistics": {"plain": 1.0, "word_problem": 0.5},
        },
    )
    session = LabratSessionState(
        session_id="session-1",
        latest_report=result,
    )

    assert result.error is None
    assert session.latest_report is result
    assert session.latest_report.content.startswith("## Verdict")
    assert session.latest_report.input_summary["hypothesis"] == (
        "Word problems reduce exact-answer rate."
    )
```

Update `test_chat_command_and_tool_event_models_store_visible_records` with:

```python
    report_message = LabratChatMessage(
        role="assistant",
        kind="report",
        content="## Verdict\nInconclusive.",
    )

    assert report_message.kind == "report"
```

Update `test_labrat_session_state_defaults_to_empty_workflow_records` with:

```python
    assert session.latest_report is None
```

- [ ] **Step 2: Write failing settings tests**

Update `test_labrat_settings_defaults_are_stage3_safe` in
`tests/labrat_sk/test_settings.py` with:

```python
    assert settings.analyser_llm == LLMSettings(
        provider="openrouter",
        model="openai/gpt-5.4",
        temperature=0,
        max_tokens=1200,
        prompt_path=tmp_path / "prompts" / "labrat_analyser.md",
    )
```

Update the `settings.json` payload in
`test_load_labrat_settings_reads_own_settings_section` with this sibling to
`planner`:

```python
                    "analyser": {
                        "provider": "openrouter",
                        "model": "analyser-model",
                        "temperature": 0.0,
                        "max_tokens": 777,
                        "prompt_path": "prompts/custom_analyser.md",
                    },
```

Add this assertion after the existing `planner_llm` assertion:

```python
    assert settings.analyser_llm == LLMSettings(
        provider="openrouter",
        model="analyser-model",
        temperature=0.0,
        max_tokens=777,
        prompt_path=tmp_path / "prompts" / "custom_analyser.md",
    )
```

- [ ] **Step 3: Run model and settings tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow_models.py::test_report_result_records_content_and_session_slot tests\labrat_sk\test_settings.py -q
```

Expected: failures because `ReportResult`, chat kind `report`, and
`LabratSettings.analyser_llm` do not exist.

- [ ] **Step 4: Implement report model contracts**

In `labrat_sk/models.py`, update `ChatMessageKind`:

```python
ChatMessageKind = Literal["text", "error", "tool_event", "script", "json", "report"]
```

Add `ReportResult` after `ExecutionResult`:

```python
class ReportResult(BaseModel):
    success: bool
    content: str = ""
    error: str | None = None
    input_summary: dict[str, Any] = Field(default_factory=dict)
```

Add to `LabratSessionState` after `latest_execution_result`:

```python
    latest_report: ReportResult | None = None
```

- [ ] **Step 5: Implement analyser settings**

In `labrat_sk/settings.py`, add this field after `planner_llm`:

```python
    analyser_llm: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            provider="openrouter",
            model="openai/gpt-5.4",
            temperature=0,
            max_tokens=1200,
            prompt_path=Path("prompts") / "labrat_analyser.md",
        )
    )
```

Update `model_post_init`:

```python
    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()
        self.planner_llm = _resolve_llm_paths(self.project_root, self.planner_llm)
        self.analyser_llm = _resolve_llm_paths(self.project_root, self.analyser_llm)
```

In `load_labrat_settings`, add:

```python
    analyser = _section(labrat, "analyser")
```

Pass `analyser_llm` into the returned `LabratSettings`:

```python
        analyser_llm=merge_llm_settings(
            defaults.analyser_llm,
            LLMSettings.model_validate(analyser),
        ),
```

Place it immediately after the `planner_llm` argument in the constructor call.

- [ ] **Step 6: Run model and settings tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow_models.py tests\labrat_sk\test_settings.py -q
```

Expected: all workflow model and settings tests pass.

- [ ] **Step 7: Commit Task 1**

Run:

```powershell
git add labrat_sk\models.py labrat_sk\settings.py tests\labrat_sk\test_workflow_models.py tests\labrat_sk\test_settings.py
git commit -m "feat: add labrat report state and analyser settings"
```

Expected: commit succeeds and includes only those four paths.

---

## Task 2: Add Analyser Prompt And Backend Module

**Files:**
- Create: `prompts/labrat_analyser.md`
- Create: `labrat_sk/analyser.py`
- Test: `tests/labrat_sk/test_analyser.py`

- [ ] **Step 1: Write failing analyser tests**

Create `tests/labrat_sk/test_analyser.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from labrat_sk.analyser import (
    AnalyserPromptInputs,
    build_analyser_input_summary,
    generate_analyser_report,
    render_analyser_prompt,
)
from labrat_sk.models import (
    ConditionDefinition,
    ExecutionResult,
    ExperimentDesign,
    LabratSessionState,
    ReportResult,
    SavedScript,
)
from labrat_sk.settings import LabratSettings


def _session() -> LabratSessionState:
    return LabratSessionState(
        session_id="session-1",
        experiment_design=ExperimentDesign(
            hypothesis="Word problems reduce exact-answer rate.",
            selected_runner_name="run_math_model",
            selected_evaluator_name="evaluate_exact_answer",
            selected_independent_variable_name="presentation.wording",
            conditions=[
                ConditionDefinition(
                    condition_id="plain",
                    label="Plain",
                    values={"presentation.wording": "plain"},
                ),
                ConditionDefinition(
                    condition_id="word_problem",
                    label="Word problem",
                    values={"presentation.wording": "word_problem"},
                ),
            ],
            selected_statistic_function_name="boolean_rate_by_condition",
            replicates_per_condition=2,
        ),
        current_script=SavedScript(script="secret_script_body = True"),
        latest_execution_result=ExecutionResult(
            success=True,
            trial_results=[
                {"condition_id": "plain", "raw_output": "5"},
                {"condition_id": "word_problem", "raw_output": "4"},
            ],
            observations={"plain": [True, True], "word_problem": [False, True]},
            statistics={"plain": 1.0, "word_problem": 0.5},
        ),
    )


def test_build_analyser_input_summary_includes_results_without_script() -> None:
    summary = build_analyser_input_summary(_session())

    assert summary["hypothesis"] == "Word problems reduce exact-answer rate."
    assert summary["selected_runner_name"] == "run_math_model"
    assert summary["selected_evaluator_name"] == "evaluate_exact_answer"
    assert summary["replicates_per_condition"] == 2
    assert summary["trial_results"] == [
        {"condition_id": "plain", "raw_output": "5"},
        {"condition_id": "word_problem", "raw_output": "4"},
    ]
    assert summary["observations"] == {
        "plain": [True, True],
        "word_problem": [False, True],
    }
    assert summary["statistics"] == {"plain": 1.0, "word_problem": 0.5}
    assert "script" not in summary
    assert "secret_script_body" not in str(summary)


def test_render_analyser_prompt_contains_scientific_constraints(tmp_path: Path) -> None:
    prompt_path = tmp_path / "analyser.md"
    prompt_path.write_text(
        "INPUT={{ANALYSER_INPUT_JSON}}\n"
        "RULES={{REPORT_CONSTRAINTS}}\n",
        encoding="utf-8",
    )

    prompt = render_analyser_prompt(
        AnalyserPromptInputs(
            analyser_input_json='{"hypothesis":"H","statistics":{"a":1}}',
            report_constraints=(
                "Do not compute new statistics. Do not say proven."
            ),
        ),
        prompt_path=prompt_path,
    )

    assert '"hypothesis":"H"' in prompt
    assert '"statistics":{"a":1}' in prompt
    assert "Do not compute new statistics" in prompt
    assert "Do not say proven" in prompt


def test_default_analyser_prompt_forbids_recomputation_and_proven_language() -> None:
    prompt = render_analyser_prompt(
        AnalyserPromptInputs(
            analyser_input_json='{"trial_results":[],"statistics":{"plain":1.0}}',
            report_constraints=(
                "Use trial_results only as raw audit context. "
                "Do not compute new statistics from it."
            ),
        )
    )

    assert "Use trial_results only as raw audit context" in prompt
    assert "Do not compute new statistics" in prompt
    assert "must not say the hypothesis is proven" in prompt
    assert "## Verdict" in prompt


class FakeChat:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[HumanMessage] = []
        self.configs: list[Any] = []

    def invoke(self, messages: list[HumanMessage], config: Any = None) -> AIMessage:
        self.messages = messages
        self.configs.append(config)
        return AIMessage(content=self.response)


class FailingChat:
    def invoke(self, messages: list[HumanMessage], config: Any = None) -> AIMessage:
        del messages, config
        raise RuntimeError("analyser unavailable")


def test_generate_analyser_report_returns_markdown_with_fake_chat(tmp_path: Path) -> None:
    chat = FakeChat("## Verdict\nSupported\n\n## What Was Tested\nA compact test.")

    result = generate_analyser_report(
        _session(),
        labrat_settings=LabratSettings(project_root=tmp_path),
        chat_model=chat,
    )

    assert isinstance(result, ReportResult)
    assert result.success is True
    assert result.content.startswith("## Verdict")
    assert result.input_summary["statistics"] == {
        "plain": 1.0,
        "word_problem": 0.5,
    }
    assert "secret_script_body" not in chat.messages[0].content


def test_generate_analyser_report_returns_failure_on_llm_error(tmp_path: Path) -> None:
    result = generate_analyser_report(
        _session(),
        labrat_settings=LabratSettings(project_root=tmp_path),
        chat_model=FailingChat(),
    )

    assert result.success is False
    assert result.content == ""
    assert result.error == "analyser unavailable"
```

- [ ] **Step 2: Run analyser tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_analyser.py -q
```

Expected: failure because `labrat_sk.analyser` does not exist.

- [ ] **Step 3: Add analyser prompt**

Create `prompts/labrat_analyser.md`:

````markdown
You are Labrat's scientific analyser. Write a concise scientific report from the supplied experiment summary.

Input:

```json
{{ANALYSER_INPUT_JSON}}
```

Rules:

{{REPORT_CONSTRAINTS}}

Output exactly these Markdown sections:

```text
## Verdict
## What Was Tested
## Results
## Interpretation
## Limitations / Criticism
## Recommendations
## Next Experiment
```

Verdict must be one of: Supported, Not supported, Inconclusive.

Use `trial_results` only as raw audit context. Do not compute new statistics from it. Do not override the supplied statistics. Base the verdict on the supplied statistics and observations.

The report must not say the hypothesis is proven. Say whether the observed evidence supports, fails to support, or is inconclusive for the hypothesis, given the method and limitations.

Do not mention Python code. Do not ask for more data. Keep the report between 250 and 400 words.
````

- [ ] **Step 4: Implement `labrat_sk/analyser.py`**

Create `labrat_sk/analyser.py`:

```python
from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from char_lab.config import Settings as CharLabSettings
from char_lab.config import load_settings as load_char_lab_settings
from char_lab.llm.client import build_chat_model
from labrat_sk.models import LabratSessionState, ReportResult
from labrat_sk.settings import LabratSettings, load_labrat_settings
from labrat_sk.tracing import configure_langsmith_environment, langsmith_runnable_config


DEFAULT_ANALYSER_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "labrat_analyser.md"
)

REPORT_CONSTRAINTS = (
    "Use trial_results only as raw audit context. Do not compute new statistics "
    "from it. Do not override the supplied statistics. Base the verdict on the "
    "supplied statistics and observations. Do not say the hypothesis is proven. "
    "Use only Supported, Not supported, or Inconclusive as the verdict label."
)


class AnalyserPromptInputs(BaseModel):
    analyser_input_json: str
    report_constraints: str


def build_analyser_input_summary(session: LabratSessionState) -> dict[str, Any]:
    if session.experiment_design is None:
        raise ValueError("experiment design is required before report generation")
    execution = session.latest_execution_result
    if execution is None or not execution.success:
        raise ValueError("successful execution result is required before report generation")
    if execution.observations is None:
        raise ValueError("execution observations are required before report generation")
    if execution.statistics is None:
        raise ValueError("execution statistics are required before report generation")

    design = session.experiment_design
    evaluator = design.selected_evaluator_name
    if not evaluator:
        evaluator = f"script-local evaluator: {design.script_local_evaluator_rationale}"

    return {
        "hypothesis": design.hypothesis,
        "selected_independent_variable_name": design.selected_independent_variable_name,
        "conditions": [condition.model_dump(mode="json") for condition in design.conditions],
        "selected_runner_name": design.selected_runner_name,
        "selected_evaluator_name": evaluator,
        "selected_statistic_function_name": design.selected_statistic_function_name,
        "replicates_per_condition": design.replicates_per_condition,
        "observations": execution.observations,
        "statistics": execution.statistics,
        "trial_results": execution.trial_results,
    }


def render_analyser_prompt(
    inputs: AnalyserPromptInputs,
    *,
    prompt_path: Path | None = None,
) -> str:
    path = prompt_path or DEFAULT_ANALYSER_PROMPT_PATH
    prompt = path.read_text(encoding="utf-8")
    replacements = {
        "ANALYSER_INPUT_JSON": inputs.analyser_input_json,
        "REPORT_CONSTRAINTS": inputs.report_constraints,
    }
    for key, value in replacements.items():
        prompt = prompt.replace(f"{{{{{key}}}}}", value)
    return prompt


def generate_analyser_report(
    session: LabratSessionState,
    *,
    labrat_settings: LabratSettings | None = None,
    char_lab_settings: CharLabSettings | None = None,
    chat_model: Any = None,
) -> ReportResult:
    try:
        settings = labrat_settings or load_labrat_settings()
        input_summary = build_analyser_input_summary(session)
        prompt = render_analyser_prompt(
            AnalyserPromptInputs(
                analyser_input_json=json.dumps(
                    input_summary,
                    ensure_ascii=False,
                    default=str,
                ),
                report_constraints=REPORT_CONSTRAINTS,
            ),
            prompt_path=settings.analyser_llm.prompt_path,
        )
        chat = chat_model or _build_chat(settings, char_lab_settings)
        config = langsmith_runnable_config(
            settings,
            session_id=session.session_id,
            run_name="analyser",
            tags=["analyser"],
            metadata={"phase": session.status.phase},
        )
        response = _invoke_chat(chat, [HumanMessage(content=prompt)], config)
        content = str(response.content if isinstance(response, AIMessage) else response)
        return ReportResult(
            success=True,
            content=content,
            input_summary=input_summary,
        )
    except Exception as error:
        return ReportResult(success=False, error=str(error))


def _build_chat(
    labrat_settings: LabratSettings,
    char_lab_settings: CharLabSettings | None,
) -> Any:
    resolved_char_lab_settings = char_lab_settings or load_char_lab_settings(
        labrat_settings.project_root
    )
    configure_langsmith_environment(labrat_settings)
    return build_chat_model(
        settings=resolved_char_lab_settings,
        llm_settings=labrat_settings.analyser_llm,
    )


def _invoke_chat(chat: Any, messages: list[HumanMessage], config: Any) -> Any:
    sync_invoke = getattr(chat, "invoke", None)
    if callable(sync_invoke):
        return sync_invoke(messages, config=config)
    async_invoke = getattr(chat, "ainvoke", None)
    if callable(async_invoke):
        result = async_invoke(messages, config=config)
        if inspect.isawaitable(result):
            return asyncio.run(cast(Coroutine[Any, Any, Any], result))
    raise TypeError("analyser chat model must expose invoke or ainvoke")
```

- [ ] **Step 5: Run analyser tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_analyser.py -q
```

Expected: all analyser tests pass.

- [ ] **Step 6: Run focused backend tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_analyser.py tests\labrat_sk\test_settings.py tests\labrat_sk\test_workflow_models.py -q
```

Expected: all focused backend tests pass.

- [ ] **Step 7: Commit Task 2**

Run:

```powershell
git add labrat_sk\analyser.py prompts\labrat_analyser.md tests\labrat_sk\test_analyser.py
git commit -m "feat: add labrat analyser report client"
```

Expected: commit succeeds and includes only analyser module, analyser prompt, and analyser tests.

---

## Task 3: Wire Generate Report Workflow

**Files:**
- Modify: `labrat_sk/workflow.py`
- Test: `tests/labrat_sk/test_workflow.py`

- [ ] **Step 1: Write failing workflow tests**

Update imports in `tests/labrat_sk/test_workflow.py`:

```python
from labrat_sk.models import (
    ExecutionResult,
    LabratChatMessage,
    ReportResult,
    SavedScript,
    ScriptCheckResult,
    WorkflowCommand,
)
```

Add this helper near `_runtime_with_fake_runner`:

```python
def _executed_report_session():
    session = create_initial_labrat_session("session-1")
    session.experiment_design = ExperimentDesign(
        hypothesis="Word problems reduce exact-answer rate.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="evaluate_exact_answer",
        selected_independent_variable_name="presentation.wording",
        conditions=[
            ConditionDefinition(
                condition_id="plain",
                label="Plain",
                values={"presentation.wording": "plain"},
            ),
            ConditionDefinition(
                condition_id="word_problem",
                label="Word problem",
                values={"presentation.wording": "word_problem"},
            ),
        ],
        selected_statistic_function_name="boolean_rate_by_condition",
        replicates_per_condition=1,
    )
    session.latest_execution_result = ExecutionResult(
        success=True,
        trial_results=[],
        observations={"plain": [True], "word_problem": [False]},
        statistics={"plain": 1.0, "word_problem": 0.0},
    )
    return session
```

Also update the imports from `labrat_sk.models` to include `ConditionDefinition`
and `ExperimentDesign`.

Replace `test_handle_generate_report_command_returns_stage3_stub` with:

```python
def test_handle_generate_report_command_blocks_before_successful_execution() -> None:
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(session, WorkflowCommand(kind="generate_report"))

    assert updated.latest_report is None
    assert updated.chat_messages[-1].role == "assistant"
    assert updated.chat_messages[-1].kind == "error"
    assert updated.chat_messages[-1].content == (
        "Run a checked script successfully before generating a report."
    )
```

Add these tests:

```python
def test_handle_generate_report_command_stores_report_and_appends_chat() -> None:
    session = _executed_report_session()

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="generate_report"),
        analyser_client=lambda _session: ReportResult(
            success=True,
            content="## Verdict\nSupported",
            input_summary={"statistics": {"plain": 1.0}},
        ),
    )

    assert updated.latest_report is not None
    assert updated.latest_report.content == "## Verdict\nSupported"
    assert updated.chat_messages[-1].role == "assistant"
    assert updated.chat_messages[-1].kind == "report"
    assert updated.chat_messages[-1].content == "## Verdict\nSupported"
    assert updated.chat_messages[-1].payload == {
        "success": True,
        "content": "## Verdict\nSupported",
        "error": None,
        "input_summary": {"statistics": {"plain": 1.0}},
    }


def test_handle_generate_report_command_keeps_previous_report_on_failure() -> None:
    session = _executed_report_session()
    session.latest_report = ReportResult(
        success=True,
        content="## Verdict\nPrevious",
    )

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="generate_report"),
        analyser_client=lambda _session: ReportResult(
            success=False,
            error="analyser unavailable",
        ),
    )

    assert updated.latest_report is not None
    assert updated.latest_report.content == "## Verdict\nPrevious"
    assert updated.chat_messages[-1].kind == "error"
    assert updated.chat_messages[-1].content == (
        "Report generation failed.\n\nError reason: analyser unavailable"
    )


def test_handle_generate_report_command_regenerates_report() -> None:
    session = _executed_report_session()
    session.latest_report = ReportResult(
        success=True,
        content="## Verdict\nOld",
    )

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="generate_report"),
        analyser_client=lambda _session: ReportResult(
            success=True,
            content="## Verdict\nNew",
        ),
    )

    assert updated.latest_report is not None
    assert updated.latest_report.content == "## Verdict\nNew"
    assert updated.chat_messages[-1].kind == "report"
    assert updated.chat_messages[-1].content == "## Verdict\nNew"
```

- [ ] **Step 2: Run workflow tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: failures because `handle_labrat_command` has no `analyser_client`
argument and report generation still returns the Stage 3 stub.

- [ ] **Step 3: Implement workflow report branch**

In `labrat_sk/workflow.py`, add imports:

```python
from collections.abc import Callable

from labrat_sk.analyser import generate_analyser_report
from labrat_sk.models import (
    DomainRuntime,
    LabratChatMessage,
    LabratSessionState,
    ReportResult,
    WorkflowCommand,
)
```

Add a type alias near `_COMMAND_LABELS`:

```python
AnalyserClient = Callable[[LabratSessionState], ReportResult]
```

Update `handle_labrat_command` signature:

```python
def handle_labrat_command(
    session: LabratSessionState,
    command: WorkflowCommand,
    *,
    planner_client: PlannerClient | None = None,
    analyser_client: AnalyserClient | None = None,
    domain_runtime: DomainRuntime | None = None,
    labrat_settings: LabratSettings | None = None,
    record_user_message: bool = True,
) -> LabratSessionState:
```

Replace the `generate_report` branch:

```python
    if command.kind == "generate_report":
        return _handle_generate_report_command(
            session,
            analyser_client=analyser_client,
            labrat_settings=labrat_settings,
        )
```

Add this helper before `_run_planner_command`:

```python
def _handle_generate_report_command(
    session: LabratSessionState,
    *,
    analyser_client: AnalyserClient | None,
    labrat_settings: LabratSettings | None,
) -> LabratSessionState:
    if (
        session.latest_execution_result is None
        or not session.latest_execution_result.success
    ):
        _append_error(
            session,
            "Run a checked script successfully before generating a report.",
        )
        return session
    if session.experiment_design is None:
        _append_error(
            session,
            "Experiment design is required before generating a report.",
        )
        return session

    settings = labrat_settings or load_labrat_settings()
    result = (
        analyser_client(session)
        if analyser_client is not None
        else generate_analyser_report(session, labrat_settings=settings)
    )
    if result.success:
        session.latest_report = result
        session.chat_messages.append(
            LabratChatMessage(
                role="assistant",
                kind="report",
                content=result.content,
                payload=result.model_dump(mode="json"),
            )
        )
    else:
        error_description = "Report generation failed."
        if result.error:
            error_description += f"\n\nError reason: {result.error}"
        _append_error(session, error_description)
    return session
```

- [ ] **Step 4: Run workflow tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: all workflow tests pass.

- [ ] **Step 5: Run focused backend tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_analyser.py tests\labrat_sk\test_workflow.py tests\labrat_sk\test_workflow_models.py -q
```

Expected: all focused backend tests pass.

- [ ] **Step 6: Commit Task 3**

Run:

```powershell
git add labrat_sk\workflow.py tests\labrat_sk\test_workflow.py
git commit -m "feat: wire labrat report generation workflow"
```

Expected: commit succeeds and includes only workflow and workflow tests.

---

## Task 4: Surface Reports In Streamlit

**Files:**
- Modify: `labrat_streamlit/components.py`
- Test: `tests/labrat_streamlit/test_components.py`
- Test: `tests/labrat_streamlit/test_app.py`

- [ ] **Step 1: Write failing Streamlit component tests**

Update imports in `tests/labrat_streamlit/test_components.py`:

```python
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
```

Add this test after `test_status_items_for_session_reports_execution_result`:

```python
def test_status_items_for_session_reports_generated_report() -> None:
    session = LabratSessionState(
        session_id="reported",
        latest_report=ReportResult(
            success=True,
            content="## Verdict\nSupported",
        ),
    )

    assert ("Report", "generated") in status_items_for_session(session)
```

Add this test after `test_chat_message_markdown_labels_user_text`:

```python
def test_chat_message_markdown_leaves_report_markdown_unescaped() -> None:
    message = LabratChatMessage(
        role="assistant",
        kind="report",
        content="## Verdict\nSupported",
    )

    assert chat_message_markdown(message) == "## Verdict\nSupported"
```

- [ ] **Step 2: Write failing Streamlit app test**

Add this test to `tests/labrat_streamlit/test_app.py` after
`test_render_chat_displays_json_payload_as_json`:

```python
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
```

- [ ] **Step 3: Run Streamlit tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_streamlit -q
```

Expected: failures because report status and report Markdown rendering are not implemented.

- [ ] **Step 4: Update component helpers**

In `labrat_streamlit/components.py`, update `status_items_for_session`:

```python
    report_status = "not generated"
    if session.latest_report is not None and session.latest_report.success:
        report_status = "generated"
```

Pass `report_status=report_status` instead of the hardcoded value:

```python
    return status_items(
        domain_status=domain_status,
        script_status=script_status,
        execution_status=execution_status,
        report_status=report_status,
    )
```

Update `chat_message_markdown` so reports render as Markdown:

```python
def chat_message_markdown(message: LabratChatMessage | dict[str, Any]) -> str:
    data = _message_data(message)
    kind = str(data.get("kind", "text"))
    content = str(data.get("content", ""))
    if kind == "report":
        return content
    role = _escape_text(str(data.get("role", "assistant")).title())
    escaped_content = _escape_text(content)
    if kind == "text":
        return f"**{role}**\n\n{escaped_content}"
    return f"**{role}** `{kind}`\n\n{escaped_content}"
```

- [ ] **Step 5: Confirm app rendering needs no special branch**

Read `_render_chat` in `labrat_streamlit/app.py`. It already calls
`st.markdown(chat_message_markdown(message))` for non-error, non-json messages.
Because Task 4 Step 4 makes `chat_message_markdown` return raw Markdown for
`kind="report"`, no app code change is required in this task.

- [ ] **Step 6: Run Streamlit tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_streamlit -q
```

Expected: all Labrat Streamlit tests pass.

- [ ] **Step 7: Commit Task 4**

Run:

```powershell
git add labrat_streamlit\components.py tests\labrat_streamlit\test_components.py tests\labrat_streamlit\test_app.py
git commit -m "feat: surface labrat analyser reports"
```

Expected: commit succeeds and includes only component/report-rendering tests and
the component helper change.

---

## Task 5: Final Verification And Manual Smoke

**Files:**
- Verify all files touched by Tasks 1-4.

- [ ] **Step 1: Run focused Labrat tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
```

Expected: all focused Labrat tests pass.

- [ ] **Step 2: Run full test suite**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: full workspace test suite passes.

- [ ] **Step 3: Run lint**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected: `All checks passed!`

- [ ] **Step 4: Run type check**

Run:

```powershell
.venv\Scripts\pyright.exe
```

Expected: `0 errors, 0 warnings, 0 informations`

- [ ] **Step 5: Run whitespace diff check**

Run:

```powershell
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 6: Manual Streamlit smoke test**

Run:

```powershell
.venv\Scripts\python.exe -m streamlit run labrat_streamlit\app.py
```

Expected manual checks:

- App opens with `Generate report` button visible.
- Before execution, clicking `Generate report` shows a clear error.
- After a successful checked-script execution, clicking `Generate report` shows
  the report-generation spinner.
- The report appears in Planner chat as Markdown.
- The status row shows `Report: generated`.
- The report does not include generated Python script code.
- The report does not say the hypothesis is proven.

Stop Streamlit with `Ctrl+C`.

- [ ] **Step 7: Commit verification fixes if needed**

If verification required fixes, commit only those fixes:

```powershell
git add labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit prompts\labrat_analyser.md
git commit -m "fix: verify labrat analyser report"
```

If no files changed after verification, skip this commit.

## Review Checkpoint

After Stage 6 implementation, pause. The user should review:

- `prompts/labrat_analyser.md`
- `labrat_sk/analyser.py`
- report precondition behavior in `labrat_sk/workflow.py`
- `ReportResult` and `latest_report` state shape
- report Markdown rendering in Streamlit
- generated report tone, compression, and verdict language
