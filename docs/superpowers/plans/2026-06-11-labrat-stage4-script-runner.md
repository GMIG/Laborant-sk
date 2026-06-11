# Labrat Stage 4 Restricted Script Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add checked-script execution for Labrat so the Execute action runs the current checked script in a restricted namespace with a configurable timeout, validates required outputs, and stores structured execution results.

**Architecture:** Stage 4 adds one backend module, `labrat_sk.script_runner`, plus one durable execution result on `LabratSessionState`. The runner reuses Stage 3 script checking before execution, builds its namespace from the active `DomainRuntime`, approved statistic functions, and declared script-local evaluator helpers, then executes in a killable child process with a configurable timeout. Streamlit remains thin: Execute calls `labrat_sk.workflow`, and UI rendering reads the stored execution result.

**Tech Stack:** Python 3.13, Pydantic v2, pytest, ruff, pyright, existing Labrat models/workflow/Streamlit packages.

---

## Scope

Implement Stage 4 only:

- Add restricted script execution.
- Add `ExecutionResult`.
- Validate execution output presence and the strict `observations`/`statistics` shapes after `exec`.
- Enforce a configurable script execution timeout.
- Wire Execute button to real execution.
- Store execution failures as state and chat feedback.
- Teach the Planner prompt to use `latest_execution_result.error` when revising
  after a failed Execute.
- Clear stale execution results whenever a new script is saved.
- Show script-produced statistics in Streamlit.

Do not implement:

- analyser/report generation;
- persistence or run history;
- external domain loading;
- async/nonblocking execution;
- a separate deterministic statistics node;
- automatic re-execution after Planner saves a revised script.

## File Structure

Create:

- `labrat_sk/script_runner.py`: restricted namespace construction, checked-script execution in a killable child process, output-shape validation, timeout handling, and JSON-like serialization.
- `tests/labrat_sk/test_script_runner.py`: direct runner tests with emulated scripts and fake domain runtime.

Modify:

- `labrat_sk/models.py`: add `ExecutionResult` and `LabratSessionState.latest_execution_result`.
- `labrat_sk/settings.py`: add `script_execution_timeout_seconds` under Labrat limits.
- `labrat_sk/planner_tools.py`: clear `latest_execution_result` when `save_script` stores a new script.
- `labrat_sk/workflow.py`: replace the Stage 3 Execute stub with `execute_checked_script` and pass the configured timeout.
- `prompts/labrat_planner_stage3.md`: tell the Planner how to revise scripts after execution failures.
- `labrat_streamlit/components.py`: report execution status from `latest_execution_result`.
- `labrat_streamlit/app.py`: render execution result JSON/statistics in workflow details.
- `tests/labrat_sk/test_workflow_models.py`
- `tests/labrat_sk/test_settings.py`
- `tests/labrat_sk/test_planner.py`
- `tests/labrat_sk/test_planner_tools.py`
- `tests/labrat_sk/test_workflow.py`
- `tests/labrat_streamlit/test_components.py`
- `tests/labrat_streamlit/test_app.py`

## Contracts

### Model

Add to `labrat_sk/models.py`:

```python
class ExecutionResult(BaseModel):
    success: bool
    trial_results: ManifestScalar | dict | list | None = None
    observations: dict[str, list[FinalObservationScalar]] | None = None
    statistics: dict[str, Any] | None = None
    error: str | None = None
```

Add to `LabratSessionState`:

```python
latest_execution_result: ExecutionResult | None = None
```

### Runner API

Create in `labrat_sk/script_runner.py`:

```python
def execute_checked_script(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    *,
    timeout_seconds: float = 30.0,
) -> ExecutionResult: ...
```

Rules:

- Require `session.current_script`.
- Require `session.latest_script_check.passed is True`.
- Re-run `check_saved_script(session.current_script.script, domain_runtime, session.experiment_design)` before execution.
- Abort if the fresh check fails.
- Build globals from approved model constructors, approved domain functions, all Labrat statistic functions, general safe builtins, and declared script-local evaluator helpers.
- Do not hard-enforce `ExperimentDesign.selected_statistic_function_name` in Stage 4. The script should normally use the selected statistic, but this remains a Planner/design discipline rather than a runtime restriction.
- Execute with `exec(script, globals, locals)` inside a child process that can be terminated when the timeout expires.
- Validate that locals contain `trial_results`, `observations`, and `statistics`.
- Treat `trial_results` as permissive JSON-like output: require presence, then serialize it with `_to_json_like`; do not enforce a list or item schema in Stage 4.
- Validate `observations` is `dict[str, list[bool | int | float]]` using exact scalar types so `bool` is not treated as `int`.
- Validate `statistics` is a dict.
- Convert `trial_results` and `statistics` through the same JSON-like serialization style used in `planner_tools`.
- Store and return an `ExecutionResult` in `session.latest_execution_result`.
- On any validation or runtime error, store and return `ExecutionResult(success=False, error=...)`.
- Increment `session.status.execution_feedback_count` when execution fails.
- Return `ExecutionResult(success=False, error="script execution timed out after {timeout_seconds:g} seconds")` when the child process exceeds the timeout.

### Settings

Add to `LabratSettings`:

```python
script_execution_timeout_seconds: float = Field(default=30.0, gt=0)
```

Load it from `settings.json` under:

```json
{
  "labrat": {
    "limits": {
      "script_execution_timeout_seconds": 30.0
    }
  }
}
```

Safe builtins for all scripts:

```python
range
sum
```

Additional safe builtins only when declared in the active script-local evaluator design:

```python
str
int
float
bool
abs
len
```

String methods such as `strip`, `lower`, and `upper` are guarded by the checker and do not need to be placed in `__builtins__`.

## Task 1: Add Execution Models And Timeout Setting

**Files:**

- Modify: `labrat_sk/models.py`
- Modify: `labrat_sk/settings.py`
- Test: `tests/labrat_sk/test_workflow_models.py`
- Test: `tests/labrat_sk/test_settings.py`

- [x] **Step 1: Write failing model and settings tests**

Add this test to `tests/labrat_sk/test_workflow_models.py`:

```python
from labrat_sk.models import ExecutionResult


def test_execution_result_records_outputs_and_session_slot() -> None:
    result = ExecutionResult(
        success=True,
        trial_results=[{"condition_id": "plain", "raw_output": "5"}],
        observations={"plain": [True, False], "word_problem": [True]},
        statistics={"plain": 0.5, "word_problem": 1.0},
    )
    session = LabratSessionState(
        session_id="session-1",
        latest_execution_result=result,
    )

    assert result.error is None
    assert session.latest_execution_result is result
    assert session.latest_execution_result.statistics == {
        "plain": 0.5,
        "word_problem": 1.0,
    }
```

Update `test_labrat_settings_defaults_are_stage3_safe` in `tests/labrat_sk/test_settings.py` with:

```python
assert settings.script_execution_timeout_seconds == 30.0
```

Update the `limits` payload in `test_load_labrat_settings_reads_own_settings_section` with:

```python
"script_execution_timeout_seconds": 12.5,
```

Add this assertion to the same test:

```python
assert settings.script_execution_timeout_seconds == 12.5
```

- [x] **Step 2: Run model and settings tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow_models.py::test_execution_result_records_outputs_and_session_slot -q
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_settings.py -q
```

Expected: the workflow model test fails with `ImportError` or `NameError` for `ExecutionResult`, and the settings test fails because `script_execution_timeout_seconds` is not defined.

- [x] **Step 3: Implement model and setting**

Add `ExecutionResult` and `latest_execution_result` exactly as defined in the Contracts section.

In `LabratSettings`, add:

```python
script_execution_timeout_seconds: float = Field(default=30.0, gt=0)
```

In `load_labrat_settings`, pass:

```python
script_execution_timeout_seconds=limits.get(
    "script_execution_timeout_seconds",
    defaults.script_execution_timeout_seconds,
),
```

- [x] **Step 4: Run model and settings tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow_models.py -q
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_settings.py -q
```

Expected: all workflow model and settings tests pass.

## Task 2: Add Restricted Script Runner

**Files:**

- Create: `labrat_sk/script_runner.py`
- Test: `tests/labrat_sk/test_script_runner.py`

- [x] **Step 1: Write failing runner tests**

Create `tests/labrat_sk/test_script_runner.py`:

```python
from __future__ import annotations

from collections.abc import Callable

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    ConditionDefinition,
    DomainRuntime,
    ExecutionResult,
    ExperimentDesign,
    LabratSessionState,
    SavedScript,
    ScriptCheckResult,
    ScriptLocalEvaluatorHelper,
)
from labrat_sk.script_runner import execute_checked_script
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)


def _fake_runner(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    *,
    provider: ModelProvider,
    timeout_seconds: float,
) -> MathModelResult:
    del presentation, model, provider, timeout_seconds
    return MathModelResult(
        operation=operation,
        presentation=ProblemPresentation(),
        model="fake-model",
        prompt="prompt",
        raw_output=str(operation.a + operation.b),
        success=True,
        error=None,
    )


def _runtime_with_fake_runner() -> DomainRuntime:
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _fake_runner
    return runtime.model_copy(update={"function_registry": functions})


def _design(*, local: bool = False) -> ExperimentDesign:
    return ExperimentDesign(
        hypothesis="Plain output can be checked.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="" if local else "evaluate_exact_answer",
        script_local_evaluator_rationale=(
            "Normalize raw output before comparison." if local else ""
        ),
        script_local_evaluator_helpers=(
            [
                ScriptLocalEvaluatorHelper(name="str", rationale="Convert output."),
                ScriptLocalEvaluatorHelper(name="strip", rationale="Trim output."),
                ScriptLocalEvaluatorHelper(name="len", rationale="Require output."),
            ]
            if local
            else []
        ),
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


def _checked_session(script: str, *, local: bool = False) -> LabratSessionState:
    return LabratSessionState(
        session_id="session-1",
        experiment_design=_design(local=local),
        current_script=SavedScript(script=script),
        latest_script_check=ScriptCheckResult(passed=True),
    )


def test_execute_checked_script_runs_script_and_stores_outputs() -> None:
    session = _checked_session(
        "trial_results = [{'condition_id': 'plain', 'raw_output': '5'}]\n"
        "observations = {'plain': [True], 'word_problem': [False]}\n"
        "statistics = boolean_rate_by_condition(observations)"
    )

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert isinstance(result, ExecutionResult)
    assert result.success is True
    assert result.observations == {"plain": [True], "word_problem": [False]}
    assert result.statistics == {"plain": 1.0, "word_problem": 0.0}
    assert session.latest_execution_result == result


def test_execute_checked_script_requires_checked_script() -> None:
    session = LabratSessionState(session_id="session-1")

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert result.success is False
    assert result.error == "no checked script is ready to execute"
    assert session.latest_execution_result == result


def test_execute_checked_script_rejects_missing_output_variables() -> None:
    session = _checked_session("trial_results = []")

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert result.success is False
    assert result.error == "script did not produce required output: observations"


def test_execute_checked_script_rejects_invalid_observation_shape() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "observations = {'plain': ['yes']}\n"
        "statistics = {}"
    )

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert result.success is False
    assert result.error == "observation plain[0] must be bool, int, or float"


def test_execute_checked_script_captures_runtime_errors() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "observations = {'plain': [True]}\n"
        "statistics = 1 / 0"
    )

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert result.success is False
    assert result.error == "division by zero"
    assert session.status.execution_feedback_count == 1


def test_execute_checked_script_times_out_long_running_script() -> None:
    session = _checked_session(
        "for _ in range(10 ** 12):\n"
        "    pass\n"
        "trial_results = []\n"
        "observations = {}\n"
        "statistics = {}"
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=0.2,
    )

    assert result.success is False
    assert result.error == "script execution timed out after 0.2 seconds"
    assert session.status.execution_feedback_count == 1


def test_execute_checked_script_exposes_declared_local_evaluator_helpers() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "normalized = str(5).strip()\n"
        "observations = {'plain': [normalized == '5']}\n"
        "has_output = len(normalized) > 0\n"
        "statistics = boolean_rate_by_condition(observations)",
        local=True,
    )

    result = execute_checked_script(session, _runtime_with_fake_runner())

    assert result.success is True
    assert result.observations == {"plain": [True]}
    assert result.statistics == {"plain": 1.0}
```

- [x] **Step 2: Run runner tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_script_runner.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'labrat_sk.script_runner'`.

- [x] **Step 3: Implement `labrat_sk/script_runner.py`**

Implement these functions:

```python
from __future__ import annotations

import multiprocessing
from queue import Empty
from typing import Any

from pydantic import BaseModel

from labrat_sk.models import (
    DomainRuntime,
    ExecutionResult,
    ExperimentDesign,
    FinalObservationScalar,
    LabratSessionState,
)
from labrat_sk.planner_tools import (
    SCRIPT_LOCAL_EVALUATOR_HELPERS,
    check_saved_script,
)
from labrat_sk.statistics import STATISTIC_FUNCTIONS


_GENERAL_SAFE_BUILTINS = {"range": range, "sum": sum}
_SCRIPT_LOCAL_SAFE_BUILTINS = {
    "abs": abs,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "str": str,
}


def execute_checked_script(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    *,
    timeout_seconds: float = 30.0,
) -> ExecutionResult:
    if (
        session.current_script is None
        or session.latest_script_check is None
        or not session.latest_script_check.passed
    ):
        return _store_failure(session, "no checked script is ready to execute")
    if timeout_seconds <= 0:
        return _store_failure(session, "script execution timeout must be positive")

    fresh_check = check_saved_script(
        session.current_script.script,
        domain_runtime,
        session.experiment_design,
    )
    if not fresh_check.passed:
        session.latest_script_check = fresh_check
        return _store_failure(session, "checked script failed fresh safety check")

    child_result = _execute_with_timeout(
        session.current_script.script,
        domain_runtime,
        session.experiment_design,
        timeout_seconds,
    )
    if not child_result.success:
        return _store_failure(
            session,
            child_result.error or "script execution failed",
        )
    session.latest_execution_result = child_result
    return child_result


def _execute_with_timeout(
    script: str,
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
    timeout_seconds: float,
) -> ExecutionResult:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_execute_script_child,
        args=(script, domain_runtime, design, queue),
    )
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        return ExecutionResult(
            success=False,
            error=f"script execution timed out after {timeout_seconds:g} seconds",
        )
    try:
        payload = queue.get(timeout=1)
    except Empty:
        return ExecutionResult(
            success=False,
            error="script execution process exited without result",
        )
    return ExecutionResult.model_validate(payload)


def _execute_script_child(
    script: str,
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
    queue: Any,
) -> None:
    try:
        globals_dict = _execution_globals(domain_runtime, design)
        locals_dict: dict[str, Any] = {}
        exec(script, globals_dict, locals_dict)
        result = _execution_result_from_locals(locals_dict)
    except Exception as error:
        result = ExecutionResult(success=False, error=str(error))
    queue.put(result.model_dump(mode="python"))


def _execution_globals(
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
) -> dict[str, Any]:
    safe_builtins = dict(_GENERAL_SAFE_BUILTINS)
    for helper_name in _declared_builtin_helpers(design):
        safe_builtins[helper_name] = _SCRIPT_LOCAL_SAFE_BUILTINS[helper_name]
    return {
        "__builtins__": safe_builtins,
        **domain_runtime.model_registry,
        **domain_runtime.function_registry,
        **{statistic.name: statistic.function for statistic in STATISTIC_FUNCTIONS},
    }


def _declared_builtin_helpers(design: ExperimentDesign | None) -> set[str]:
    if design is None or design.selected_evaluator_name:
        return set()
    return {
        helper.name
        for helper in design.script_local_evaluator_helpers
        if helper.name in _SCRIPT_LOCAL_SAFE_BUILTINS
        and helper.name in SCRIPT_LOCAL_EVALUATOR_HELPERS
        and helper.rationale.strip()
    }


def _execution_result_from_locals(locals_dict: dict[str, Any]) -> ExecutionResult:
    for name in ("trial_results", "observations", "statistics"):
        if name not in locals_dict:
            raise ValueError(f"script did not produce required output: {name}")
    observations = _validate_observations(locals_dict["observations"])
    statistics = _validate_statistics(locals_dict["statistics"])
    return ExecutionResult(
        success=True,
        trial_results=_to_json_like(locals_dict["trial_results"]),
        observations=observations,
        statistics=statistics,
    )


def _validate_observations(value: Any) -> dict[str, list[FinalObservationScalar]]:
    if not isinstance(value, dict):
        raise ValueError("observations must be a condition-keyed object")
    observations: dict[str, list[FinalObservationScalar]] = {}
    for condition, values in value.items():
        if not isinstance(condition, str):
            raise ValueError("observation condition keys must be strings")
        if not isinstance(values, list):
            raise ValueError(f"observations for {condition} must be a list")
        checked_values: list[FinalObservationScalar] = []
        for index, item in enumerate(values):
            if type(item) not in (bool, int, float):
                raise ValueError(
                    f"observation {condition}[{index}] must be bool, int, or float"
                )
            checked_values.append(item)
        observations[condition] = checked_values
    return observations


def _validate_statistics(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("statistics must be an object")
    return {str(key): _to_json_like(item) for key, item in value.items()}


def _store_failure(session: LabratSessionState, error: str) -> ExecutionResult:
    session.status.execution_feedback_count += 1
    result = ExecutionResult(success=False, error=error)
    session.latest_execution_result = result
    return result


def _to_json_like(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_json_like(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_json_like(item) for key, item in value.items()}
    if value is None or type(value) in (bool, int, float, str):
        return value
    return str(value)
```

- [x] **Step 4: Run runner tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_script_runner.py -q
```

Expected: all script runner tests pass.

## Task 3: Clear Stale Execution Results On Script Save

**Files:**

- Modify: `labrat_sk/planner_tools.py`
- Test: `tests/labrat_sk/test_planner_tools.py`

- [x] **Step 1: Write failing stale-result test**

Add this test to `tests/labrat_sk/test_planner_tools.py`:

```python
from labrat_sk.models import ExecutionResult


def test_save_script_clears_previous_execution_result() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    session.latest_execution_result = ExecutionResult(
        success=True,
        trial_results=[],
        observations={"plain": [True]},
        statistics={"plain": 1.0},
    )

    result = save_script(
        session,
        runtime,
        SaveScriptArgs(script="trial_results = []\nobservations = {}\nstatistics = {}"),
    )

    assert result["success"] is True
    assert session.latest_execution_result is None
```

- [x] **Step 2: Run stale-result test and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_planner_tools.py::test_save_script_clears_previous_execution_result -q
```

Expected: FAIL because `latest_execution_result` remains populated.

- [x] **Step 3: Clear execution result inside `save_script`**

In `labrat_sk/planner_tools.py`, after storing `session.current_script`, add:

```python
session.latest_execution_result = None
```

- [x] **Step 4: Run planner-tool tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_planner_tools.py -q
```

Expected: all planner-tool tests pass.

## Task 4: Wire Execute Workflow Command

**Files:**

- Modify: `labrat_sk/workflow.py`
- Test: `tests/labrat_sk/test_workflow.py`

- [x] **Step 1: Write failing workflow execution tests**

Replace `test_handle_execute_command_returns_stage3_stub` in `tests/labrat_sk/test_workflow.py` with:

```python
from labrat_sk.models import SavedScript, ScriptCheckResult


def test_handle_execute_command_runs_checked_script() -> None:
    session = create_initial_labrat_session("session-1")
    session.current_script = SavedScript(
        script=(
            "trial_results = []\n"
            "observations = {'plain': [True]}\n"
            "statistics = boolean_rate_by_condition(observations)"
        )
    )
    session.latest_script_check = ScriptCheckResult(passed=True)

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="execute"),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.latest_execution_result is not None
    assert updated.latest_execution_result.success is True
    assert updated.latest_execution_result.statistics == {"plain": 1.0}
    assert updated.chat_messages[-1].content == "Checked script executed."


def test_handle_execute_command_reports_missing_checked_script() -> None:
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="execute"),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.latest_execution_result is not None
    assert updated.latest_execution_result.success is False
    assert updated.chat_messages[-1].kind == "error"
    assert updated.chat_messages[-1].content == "no checked script is ready to execute"
```

- [x] **Step 2: Run workflow tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: FAIL because Execute still returns the Stage 3 stub.

- [x] **Step 3: Implement Execute branch**

In `labrat_sk/workflow.py`, import and call the runner:

```python
from labrat_sk.script_runner import execute_checked_script
```

Replace the Execute branch with:

```python
if command.kind == "execute":
    settings = labrat_settings or load_labrat_settings()
    result = execute_checked_script(
        session,
        domain_runtime or load_toy_math_domain_runtime(),
        timeout_seconds=settings.script_execution_timeout_seconds,
    )
    if result.success:
        session.chat_messages.append(
            LabratChatMessage(
                role="assistant",
                content="Checked script executed.",
                kind="json",
                payload=result.model_dump(mode="json"),
            )
        )
    else:
        _append_error(session, result.error or "Script execution failed.")
    return session
```

- [x] **Step 4: Run workflow tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_workflow.py -q
```

Expected: all workflow tests pass.

## Task 5: Guide Planner Revisions After Execution Failure

**Files:**

- Modify: `prompts/labrat_planner_stage3.md`
- Test: `tests/labrat_sk/test_planner.py`

- [x] **Step 1: Write failing prompt test**

Add this test to `tests/labrat_sk/test_planner.py`:

```python
def test_default_rendered_prompt_guides_execution_error_revisions() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json=(
                '{"latest_execution_result":{"success":false,"error":"boom"}}'
            ),
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="assistant: boom",
            latest_user_message_or_command="fix it",
            latest_tool_results_json="[]",
        )
    )

    assert "latest_execution_result.error" in prompt
    assert "save_script" in prompt
    assert "press Execute again" in prompt
```

- [x] **Step 2: Run prompt test and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_planner.py::test_default_rendered_prompt_guides_execution_error_revisions -q
```

Expected: FAIL because the default prompt does not mention `latest_execution_result.error`.

- [x] **Step 3: Update execution feedback prompt rule**

In `prompts/labrat_planner_stage3.md`, replace the generic execution feedback rule with:

```markdown
- If `CURRENT_WORKFLOW_STATE_JSON` contains a failed
  `latest_execution_result`, read `latest_execution_result.error` before
  revising. If the fix requires a script change, call `save_script` with the
  corrected script; after a passing checker result, ask the user to
  press Execute again. Do not auto-execute.
```

- [x] **Step 4: Run prompt test and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk\test_planner.py::test_default_rendered_prompt_guides_execution_error_revisions -q
```

Expected: the prompt test passes.

## Task 6: Surface Execution Results In Streamlit

**Files:**

- Modify: `labrat_streamlit/components.py`
- Modify: `labrat_streamlit/app.py`
- Test: `tests/labrat_streamlit/test_components.py`
- Test: `tests/labrat_streamlit/test_app.py`

- [x] **Step 1: Write failing component status test**

Add to `tests/labrat_streamlit/test_components.py`:

```python
from labrat_sk.models import ExecutionResult


def test_status_items_for_session_reports_execution_result() -> None:
    completed = LabratSessionState(
        session_id="completed",
        latest_execution_result=ExecutionResult(
            success=True,
            trial_results=[],
            observations={"plain": [True]},
            statistics={"plain": 1.0},
        ),
    )
    failed = LabratSessionState(
        session_id="failed",
        latest_execution_result=ExecutionResult(success=False, error="boom"),
    )

    assert ("Execution", "completed") in status_items_for_session(completed)
    assert ("Execution", "failed") in status_items_for_session(failed)
```

- [x] **Step 2: Write failing app render test**

Add to `tests/labrat_streamlit/test_app.py`:

```python
from labrat_sk.models import ExecutionResult


def test_render_workflow_details_shows_execution_result(monkeypatch) -> None:
    json_values: list[dict[str, Any]] = []
    labels: list[str] = []

    @contextmanager
    def fake_expander(label: str, *, expanded: bool) -> Iterator[None]:
        labels.append(label)
        assert expanded is False
        yield

    monkeypatch.setattr(app.st, "expander", fake_expander)
    monkeypatch.setattr(app.st, "json", lambda value, *, expanded: json_values.append(value))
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
```

- [x] **Step 3: Run Streamlit tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_streamlit -q
```

Expected: FAIL because execution status and details are not rendered.

- [x] **Step 4: Update components and app**

In `status_items_for_session`, compute execution status:

```python
execution_status = "not run"
if session.latest_execution_result is not None:
    execution_status = "completed" if session.latest_execution_result.success else "failed"
```

Pass `execution_status=execution_status`.

In `_render_workflow_details`, after checker issues, add:

```python
if session.latest_execution_result is not None:
    with st.expander("Execution result", expanded=False):
        st.json(session.latest_execution_result.model_dump(mode="json"), expanded=False)
```

- [x] **Step 5: Run Streamlit tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_streamlit -q
```

Expected: all Labrat Streamlit tests pass.

## Task 7: Final Stage 4 Verification

**Files:**

- Verify all files touched by Tasks 1-6.

- [x] **Step 1: Run focused Labrat tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
```

Expected: all focused Labrat tests pass.

- [x] **Step 2: Run full tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: full workspace tests pass.

- [x] **Step 3: Run lint**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected: `All checks passed!`

- [x] **Step 4: Run type check**

Run:

```powershell
.venv\Scripts\pyright.exe
```

Expected: `0 errors, 0 warnings, 0 informations`

- [x] **Step 5: Run whitespace diff check**

Run:

```powershell
git diff --check
```

Expected: no output and exit code 0.

- [x] **Step 6: Commit Stage 4**

Run:

```powershell
git status --short
git add docs\superpowers\plans\2026-06-11-labrat-stage4-script-runner.md prompts\labrat_planner_stage3.md labrat_sk\models.py labrat_sk\settings.py labrat_sk\script_runner.py labrat_sk\planner_tools.py labrat_sk\workflow.py labrat_streamlit\components.py labrat_streamlit\app.py tests\labrat_sk\test_workflow_models.py tests\labrat_sk\test_settings.py tests\labrat_sk\test_planner.py tests\labrat_sk\test_script_runner.py tests\labrat_sk\test_planner_tools.py tests\labrat_sk\test_workflow.py tests\labrat_streamlit\test_components.py tests\labrat_streamlit\test_app.py
git commit -m "Add Labrat checked script execution"
```

Expected: commit succeeds and includes only Stage 4 execution changes.

## Review Checkpoint

After implementation, pause before Stage 5. The user should review:

- restricted namespace contents;
- checker and runner boundary;
- execution timeout default and failure behavior;
- output-shape validation strictness;
- Execute UX and error messages;
- whether Stage 5 should harden checker static validation or expand execution result display first.
