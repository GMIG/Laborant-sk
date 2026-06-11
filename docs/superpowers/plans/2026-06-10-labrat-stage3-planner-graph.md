# Labrat Stage 3 Simplified ReAct Planner Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans
> to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for
> tracking.

**Goal:** Build Stage 3 of Labrat as a Streamlit-driven guarded ReAct workflow
where the Planner uses native LangGraph/LangChain messages and tool calls,
reads the hardwired toy domain, resolves one complete experiment design, runs
controlled domain probes, writes a full script, saves it, and receives checker
feedback through the same Planner loop.

**Architecture:** One top-level synchronous LangGraph owns the Planner loop.
The graph uses native message state for the LLM/tool transcript and a compact
Labrat-owned session state for durable workflow data. Planner tools are
minimal: `read_domain`, `resolve_experiment_design`, `run_probe_runner`,
`run_probe_evaluator`, and `save_script`.

**Tech Stack:** Python 3.13, Pydantic v2, LangGraph, LangChain core
messages/tool-call conventions, existing `char_lab` LLM client infrastructure,
Streamlit, pytest, ruff, pyright.

---

## Scope Check

Stage 3 delivers:

- Native LangGraph message state with `AnyMessage`, `AIMessage.tool_calls`,
  `ToolMessage`, and `add_messages`.
- A compact Labrat session state with one coarse workflow phase.
- Planner prompt rendering from
  [labrat_planner_stage3.md](../../../prompts/labrat_planner_stage3.md).
- Production Planner client boundary that binds native tool schemas when the
  configured model supports tool calling.
- Fake Planner client support for tests; tests must not require a real LLM.
- LLM-facing Planner tools:
  - `read_domain`
  - `resolve_experiment_design`
  - `run_probe_runner`
  - `run_probe_evaluator`
  - `save_script`
- Real probe execution through `DomainRuntime.function_registry`.
- A minimal deterministic safety checker invoked internally by `save_script`.
- Streamlit integration through `labrat_sk.workflow`.

Stage 3 does not deliver:

- Actual checked-script execution.
- An analyser report generator.
- Full sandboxing.
- External domain loading.
- Persistence or run history.
- Strict output-shape validation for `trial_results`, `observations`, and
  `statistics`.

Important boundaries:

- The Planner LLM writes scripts. There is no backend script generator.
- `save_script` stores the Planner-authored script and runs the checker
  internally.
- Checker failures return to the Planner as tool results. The Planner writes
  the next script attempt.
- Probe execution is a Planner tool because it is a small controlled domain
  call.
- Actual checked-script execution is not a Planner tool.
- Statistics are computed inside the saved script, not by a later statistics
  node.
- The graph loops `planner -> tools -> planner` until the Planner returns a
  normal assistant message/question or the loop budget is exhausted.
- If a later execution failure produces a revised checked script, the graph
  must stop and ask the user to press Execute again. It must not auto-execute a
  revised script.

## Existing Code Context

Stage 2 currently provides:

- `labrat_sk.models.DomainRuntime`
  - `domain_manifest: DomainManifest`
  - `model_registry: dict[str, type[Any]]`
  - `function_registry: dict[str, Callable[..., Any]]`
- `labrat_sk.domain.load_toy_math_domain_runtime()`
- `toy_math_domain.LABRAT_MODELS`
  - `ArithmeticOperation`
  - `ProblemPresentation`
  - `MathModelResult`
- `toy_math_domain.LABRAT_FUNCTIONS`
  - `run_math_model`
  - `evaluate_exact_answer`
  - `evaluate_format_compliance`
- deterministic toy annotation overlay with variable names such as:
  - `operation.a`
  - `operation.b`
  - `operation.operation`
  - `presentation.wording`
  - `presentation.answer_format`
  - `presentation.include_distractor`

The toy runner `run_math_model` is synchronous and internally uses
`asyncio.run`. Keep Stage 3 graph invocation synchronous so direct probe calls
do not run inside an active event loop. The Planner client may call an async
chat model internally by wrapping it in `asyncio.run` when no sync `invoke`
method exists.

## File Structure

Create:

- `labrat_sk/settings.py`: Labrat settings parser for Planner LLM, loop limits,
  retry limits, prompt path, and LangSmith config.
- `labrat_sk/tracing.py`: optional LangSmith `RunnableConfig` builder and
  payload sanitizer.
- `labrat_sk/statistics.py`: Labrat-owned statistic functions and
  Planner-facing statistic metadata.
- `labrat_sk/planner.py`: prompt rendering, tool schema definitions, message
  construction, and Planner client boundary.
- `labrat_sk/planner_tools.py`: Planner tool argument models, validation
  helpers, tool execution, internal script checker, and guarded dispatcher.
- `labrat_sk/graph.py`: synchronous LangGraph state, nodes, routers, and graph
  builder.
- `labrat_sk/workflow.py`: public API called by Streamlit.
- `tests/labrat_sk/test_workflow_models.py`
- `tests/labrat_sk/test_settings.py`
- `tests/labrat_sk/test_tracing.py`
- `tests/labrat_sk/test_statistics.py`
- `tests/labrat_sk/test_planner.py`
- `tests/labrat_sk/test_planner_tools.py`
- `tests/labrat_sk/test_graph.py`
- `tests/labrat_sk/test_workflow.py`

Modify:

- `labrat_sk/models.py`: add Stage 3 workflow contracts.
- `prompts/labrat_planner_stage3.md`: keep aligned with tool names and state
  fields.
- `labrat_streamlit/state.py`: add `LabratSessionState` storage helpers.
- `labrat_streamlit/components.py`: render Labrat chat/tool/script/json
  messages.
- `labrat_streamlit/app.py`: replace shell handlers with `labrat_sk.workflow`.
- `tests/labrat_streamlit/test_state.py`
- `tests/labrat_streamlit/test_components.py`
- `tests/labrat_streamlit/test_app.py`

Do not create in Stage 3:

- `labrat_sk/script_runner.py`
- an analyser module
- external domain loader modules

---

## Core State Structures

Add these structures to `labrat_sk/models.py`. Keep existing manifest/domain
models unchanged.

```python
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
```

Aliases:

```python
WorkflowCommandKind = Literal[
    "chat",
    "generate_script",
    "execute",
    "generate_report",
]

PlannerToolName = Literal[
    "read_domain",
    "resolve_experiment_design",
    "run_probe_runner",
    "run_probe_evaluator",
    "save_script",
]

WorkflowPhase = Literal[
    "new",
    "domain_loaded",
    "design_ready",
    "script_ready",
    "blocked",
]

ObservationValueType = Literal["bool", "int", "float", "str"]
FinalObservationScalar = bool | int | float
ChatRole = Literal["user", "assistant", "tool", "system"]
ChatMessageKind = Literal["text", "error", "tool_event", "script", "json"]
ToolEventPhase = Literal["started", "completed", "blocked", "error"]
```

Statistic function records:

```python
class StatisticFunction(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    accepted_observation_types: list[Literal["bool", "int", "float"]]
    function: Callable[[dict[str, list[FinalObservationScalar]]], Any]
```

`StatisticFunction` is Labrat-owned and domain-agnostic. It is not part of
`DomainRuntime` and not part of `DomainManifest`. The Planner receives
`StatisticFunction.model_dump(mode="json", exclude={"function"})`, so the LLM
sees names, descriptions, and accepted observation types but never sees Python
callable objects.

Workflow status:

```python
class LabratWorkflowStatus(BaseModel):
    phase: WorkflowPhase = "new"
    loop_iteration_count: int = 0
    script_save_attempts: int = 0
    checker_feedback_count: int = 0
    execution_feedback_count: int = 0
    probe_call_count: int = 0
    last_error: str | None = None
```

Do not add per-object lifecycle statuses such as `condition_status` or
`script_status`. Result objects may have factual fields such as `success` or
`passed`.

Chat, command, and visible event records:

```python
class WorkflowCommand(BaseModel):
    kind: WorkflowCommandKind
    content: str = ""


class LabratChatMessage(BaseModel):
    role: ChatRole
    content: str
    kind: ChatMessageKind = "text"
    payload: dict[str, Any] | None = None


class ToolEvent(BaseModel):
    tool_name: str
    phase: ToolEventPhase
    summary: str
    payload: dict[str, Any] | None = None
```

Experiment design:

```python
class ConditionDefinition(BaseModel):
    condition_id: str
    label: str
    values: dict[str, ManifestScalar] = Field(default_factory=dict)
    rationale: str = ""


class ExperimentDesign(BaseModel):
    hypothesis: str
    selected_runner_name: str
    selected_evaluator_name: str
    script_local_evaluator_rationale: str = ""
    script_local_evaluator_helpers: list[ScriptLocalEvaluatorHelper] = Field(default_factory=list)
    selected_independent_variable_name: str
    selected_control_variable_names: list[str] = Field(default_factory=list)
    control_values: dict[str, ManifestScalar] = Field(default_factory=dict)
    conditions: list[ConditionDefinition]
    selected_statistic_function_name: str
    replicates_per_condition: int
    rationale: str = ""
```

Rules:

- exactly one runner;
- either one approved domain evaluator, or an empty evaluator name with a
  script-local evaluator rationale;
- when using script-local evaluator logic, helper calls and methods must be
  declared by name with a rationale before the checker will allow them;
- exactly one independent variable;
- at least two conditions;
- condition IDs are generated by the Planner and must be unique in the design;
- `values` maps manifest variable name to condition value;
- `replicates_per_condition` is selected by the Planner. The prompt recommends
  `3` for exploratory MVP runs, but the backend does not default it.

Script-local evaluator helper records:

```python
class ScriptLocalEvaluatorHelper(BaseModel):
    name: str
    rationale: str
```

Allowed helper names:

```text
str
int
float
bool
abs
len
strip
lower
upper
```

Comparisons and boolean operators are Python syntax, not helper calls, and do
not need helper declarations. Stage 3 uses soft enforcement: the checker
verifies that evaluator helper calls and methods are declared in the active
design, but it does not prove they appear only in evaluator logic.

Probe scratch records:

```python
class ProbeRunnerResult(BaseModel):
    runner_name: str
    inputs: dict[str, Any]
    output: ManifestScalar | dict | list | None
    success: bool
    error: str | None = None
    rationale: str = ""


class ProbeEvaluatorResult(BaseModel):
    evaluator_name: str
    runner_output: ManifestScalar | dict | list | None
    output: ManifestScalar | dict | list | None
    adapted_observation: FinalObservationScalar | None = None
    success: bool
    error: str | None = None
    rationale: str = ""
```

Probe records are scratch/debug state. They do not alter workflow phase except
for fatal tool failures that set `phase = "blocked"`.

Script records:

```python
class CheckerIssue(BaseModel):
    code: str
    message: str
    line: int | None = None
    column: int | None = None


class ScriptCheckResult(BaseModel):
    passed: bool
    issues: list[CheckerIssue] = Field(default_factory=list)


class SavedScript(BaseModel):
    script: str
    rationale: str = ""
```

For MVP, the checker validates syntax and safety only. It does not yet enforce
that the script assigns `trial_results`, `observations`, and `statistics`.
Those output-shape checks are explicit future work.

Session state:

```python
class LabratSessionState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str
    status: LabratWorkflowStatus = Field(default_factory=LabratWorkflowStatus)
    chat_messages: list[LabratChatMessage] = Field(default_factory=list)
    visible_tool_events: list[ToolEvent] = Field(default_factory=list)

    domain_manifest: DomainManifest | None = None
    experiment_design: ExperimentDesign | None = None
    current_script: SavedScript | None = None
    latest_script_check: ScriptCheckResult | None = None

    latest_runner_probe: ProbeRunnerResult | None = None
    latest_evaluator_probe: ProbeEvaluatorResult | None = None
```

## Core Planner Tool Contracts

All tools receive the current `LabratSessionState`, `DomainRuntime`, and
Labrat-owned statistic function list from the graph, not from the LLM. All
LLM-facing arguments are Pydantic models.

### `read_domain`

Purpose:

- load or reload the current hardwired toy domain runtime;
- store `domain_manifest`;
- set `status.phase = "domain_loaded"`;
- return a compact manifest summary.

Args:

```python
class ReadDomainArgs(BaseModel):
    reason: str = ""
```

Validation:

- no semantic prerequisites;
- callable repeatedly;
- repeated calls overwrite the stored manifest with the current hardwired
  manifest.

### `resolve_experiment_design`

Purpose:

- atomically validate and store the whole experiment design.

Args:

```python
class ResolveExperimentDesignArgs(BaseModel):
    hypothesis: str
    selected_runner_name: str
    selected_evaluator_name: str
    script_local_evaluator_rationale: str = ""
    script_local_evaluator_helpers: list[ScriptLocalEvaluatorHelper] = Field(default_factory=list)
    selected_independent_variable_name: str
    selected_control_variable_names: list[str] = Field(default_factory=list)
    control_values: dict[str, ManifestScalar] = Field(default_factory=dict)
    conditions: list[ConditionDefinition]
    selected_statistic_function_name: str
    replicates_per_condition: int
    rationale: str = ""
```

Validation:

- domain manifest exists;
- runner exists in `DomainRuntime.function_registry`;
- if `selected_evaluator_name` is non-empty, evaluator exists in
  `DomainRuntime.function_registry`;
- if `selected_evaluator_name` is empty, `script_local_evaluator_rationale`
  is non-empty and every declared local evaluator helper has a known name and
  a non-empty rationale;
- selected variable names exist in the manifest;
- selected independent variable is present in every condition's `values`;
- at least two conditions exist;
- condition IDs are non-empty and unique;
- control values refer only to known control variable names;
- statistic function exists in Labrat's `STATISTIC_FUNCTIONS`;
- `replicates_per_condition > 0`.

On valid:

- store `ExperimentDesign`;
- set `status.phase = "design_ready"`;
- return the stored design and a compact report.

On invalid:

- do not mutate `experiment_design`;
- return structured issues for the Planner.

### `run_probe_runner`

Purpose:

- run a direct approved runner function with explicit fully initialized inputs.

Args:

```python
class RunProbeRunnerArgs(BaseModel):
    runner_name: str
    inputs: dict[str, Any]
    rationale: str = ""
```

Validation:

- `runner_name` exists in `DomainRuntime.function_registry`;
- required inputs can be constructed into domain model objects or passed as
  approved keyword arguments;
- no hidden backend defaults are applied.

Execution:

- construct Pydantic domain model objects from nested dictionaries when the
  runner signature expects them;
- pass scalar keyword values as provided;
- call the runner synchronously;
- serialize the return value to a JSON-like payload.

On completion:

- store `latest_runner_probe`;
- increment `probe_call_count`;
- return `ProbeRunnerResult`.

### `run_probe_evaluator`

Purpose:

- run one approved evaluator on a runner output and adapt the result to a scalar
  when possible.

Args:

```python
class RunProbeEvaluatorArgs(BaseModel):
    evaluator_name: str
    runner_output: ManifestScalar | dict | list | None = None
    use_latest_runner_probe: bool = True
    rationale: str = ""
```

Validation:

- evaluator exists in `DomainRuntime.function_registry`;
- if `runner_output is None`, `use_latest_runner_probe` must be true and
  `latest_runner_probe.success` must be true;
- if neither explicit output nor usable latest output exists, return an issue.

Execution:

- deserialize or adapt `runner_output` into the evaluator's expected argument
  when possible;
- call the evaluator synchronously;
- if the evaluator returns `list[Observation]`, extract the first
  observation's `.value` as `adapted_observation`;
- if the evaluator returns a scalar directly, use it as `adapted_observation`
  when it is `bool | int | float`;
- keep the full serialized evaluator output in `output`.

On completion:

- store `latest_evaluator_probe`;
- increment `probe_call_count`;
- return `ProbeEvaluatorResult`.

### `save_script`

Purpose:

- save the Planner-authored script;
- overwrite the current script slot;
- run the internal checker immediately;
- return checker feedback to the Planner.

Args:

```python
class SaveScriptArgs(BaseModel):
    script: str
    rationale: str = ""
```

Validation and execution:

- script text must be non-empty;
- store `SavedScript` even when the checker fails;
- run `check_saved_script(script, domain_runtime, session.experiment_design)`;
- store `latest_script_check`;
- increment `script_save_attempts`;
- if checker passes, set `status.phase = "script_ready"`;
- if checker fails, keep the phase unchanged and return issues.

Checker MVP:

- parse Python AST;
- reject imports;
- reject unknown names where practical;
- reject unknown calls where practical;
- reject dynamic execution and reflection APIs;
- reject file/process/network builtins;
- reject evaluator helper calls and methods from the evaluator permission list
  unless the active design uses script-local evaluator logic and declares the
  helper by name with a rationale;
- allow assignments, literals, bounded `for` loops, simple `if` statements,
  model construction, approved domain calls, approved evaluator calls, approved
  statistic calls, declared script-local evaluator helpers, comparisons, and
  basic list/dict operations.

Checker TODO:

- validate required output variables: `trial_results`, `observations`,
  `statistics`;
- validate output shapes after execution.

## Core Planner Client Contracts

`labrat_sk/planner.py` owns:

- loading the Markdown prompt template;
- rendering compact workflow state;
- rendering compact manifest summaries;
- converting Pydantic tool schemas into model-bindable tool definitions;
- invoking the configured Planner LLM;
- exposing fake Planner clients for tests.

Prompt inputs:

```python
class PlannerPromptInputs(BaseModel):
    current_workflow_state_json: str
    domain_manifest_json: str
    statistic_functions_json: str
    available_planner_tools_json: str
    recent_chat_history: str
    latest_user_message_or_command: str
    latest_tool_results_json: str
```

Tool schema registry:

```python
PLANNER_TOOL_SCHEMAS: dict[PlannerToolName, type[BaseModel]] = {
    "read_domain": ReadDomainArgs,
    "resolve_experiment_design": ResolveExperimentDesignArgs,
    "run_probe_runner": RunProbeRunnerArgs,
    "run_probe_evaluator": RunProbeEvaluatorArgs,
    "save_script": SaveScriptArgs,
}
```

No planner prompt should reference removed tools as active tools.

## Core LangGraph Structure

Graph state:

```python
class PlannerGraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session: LabratSessionState
    command: WorkflowCommand | None
    latest_tool_results: list[dict[str, Any]]
```

Nodes:

```text
START
  -> planner

planner
  -> tools if the latest AI message has tool calls
  -> END if the latest AI message has no tool calls

tools
  -> planner
```

Required functions:

```python
def build_labrat_planner_graph(...) -> CompiledStateGraph: ...
def planner_node(state: PlannerGraphState) -> PlannerGraphState: ...
def tools_node(state: PlannerGraphState) -> PlannerGraphState: ...
def route_after_planner(state: PlannerGraphState) -> Literal["tools", "__end__"]: ...
def route_after_tools(state: PlannerGraphState) -> Literal["planner"]: ...
```

Routing rules:

- `route_after_planner` only checks whether the last AI message contains tool
  calls.
- `route_after_tools` always returns `planner`.
- Routers do not decide experiment validity or repair strategy.
- Tools enforce correctness and return issues.
- The Planner chooses the next valid action.

Tool dispatch:

- block unknown tool names;
- block tools not currently allowed by policy;
- block calls beyond loop/probe/script retry limits;
- append visible tool events for started/completed/error;
- return `ToolMessage` objects with structured JSON payloads.

Current state injection:

- There is no state-retrieval tool.
- Every Planner call receives a compact state snapshot in the prompt.
- Tool results include enough updated state context for the next Planner turn.

## Streamlit Integration

`labrat_sk/workflow.py` exposes a small API:

```python
def create_initial_labrat_session(session_id: str | None = None) -> LabratSessionState: ...
def handle_labrat_command(
    session: LabratSessionState,
    command: WorkflowCommand,
) -> LabratSessionState: ...
```

Streamlit responsibilities:

- store one `LabratSessionState` in `st.session_state`;
- pass chat messages and buttons as `WorkflowCommand`;
- render `chat_messages`, `visible_tool_events`, current design, current
  script, checker result, and probes;
- show a blocking spinner/status for graph calls and later execution calls;
- not duplicate Planner, checker, runner, or tool orchestration logic.

Stage 3 UI commands:

- chat input -> `WorkflowCommand(kind="chat", content=user_text)`;
- Generate script button -> `WorkflowCommand(kind="generate_script")`;
- Execute button -> show clear "not implemented in Stage 3" unless a later
  stage connects checked-script execution;
- Generate report button -> show clear "not implemented in Stage 3".

There is no separate Calculate statistics command in the simplified design.
Statistics are produced by the saved script when execution is implemented.

## Task 1: Add Workflow Model Contracts

- [ ] Write failing tests for `LabratWorkflowStatus`:
  - default phase is `new`;
  - only coarse phases are accepted;
  - counters default to zero.
- [ ] Write failing tests for `ConditionDefinition`:
  - accepts generated `condition_id`;
  - stores variable-name keyed `values`.
- [ ] Write failing tests for `ExperimentDesign`:
  - requires exactly one runner name;
  - accepts either one evaluator name or script-local evaluator rationale and
    helper declarations;
  - requires exactly one independent variable name;
  - accepts at least two conditions;
  - stores `replicates_per_condition`.
- [ ] Write failing tests for `ProbeRunnerResult` and `ProbeEvaluatorResult`:
  - records factual `success` and `error`;
  - does not expose lifecycle `status`.
- [ ] Write failing tests for `SavedScript` and `ScriptCheckResult`.
- [ ] Implement models in `labrat_sk/models.py`.
- [ ] Run focused model tests.

## Task 2: Add Labrat Settings And Tracing

- [ ] Write failing tests for settings defaults:
  - prompt path;
  - planner model/provider settings;
  - max loop iterations;
  - max probe calls;
  - max script save attempts;
  - LangSmith enabled flag and project name.
- [ ] Implement `labrat_sk/settings.py`.
- [ ] Write failing tests for LangSmith config:
  - disabled returns no runnable config;
  - enabled produces project/session tags;
  - payload sanitizer removes large script bodies unless explicitly allowed.
- [ ] Implement `labrat_sk/tracing.py`.
- [ ] Run focused settings/tracing tests.

## Task 3: Add Labrat Statistic Functions

- [ ] Write failing tests for `StatisticFunction`:
  - stores `name`;
  - stores `description`;
  - stores `accepted_observation_types`;
  - stores a Python callable;
  - prompt dumps exclude the callable.
- [ ] Write failing tests for `STATISTIC_FUNCTIONS`:
  - includes `boolean_rate_by_condition`;
  - includes `numeric_mean_by_condition`;
  - names are unique.
- [ ] Write failing tests for `statistic_function_by_name`:
  - returns the matching `StatisticFunction`;
  - raises a clear error for unknown names.
- [ ] Implement `labrat_sk/statistics.py`.
- [ ] Ensure statistic names are used, not generated IDs.

## Task 4: Add Planner Prompt Rendering And Tool Schemas

- [ ] Write failing tests that the prompt renderer fills:
  - current workflow state;
  - domain manifest;
  - statistic functions;
  - available planner tools;
  - recent chat history;
  - latest user message or command;
  - latest tool results.
- [ ] Write failing tests that the rendered prompt contains:
  - `resolve_experiment_design`;
  - `save_script`;
  - no active `check_script` Planner tool;
  - no active `generate_script` Planner tool.
- [ ] Write failing tests for `planner_tool_definitions`.
- [ ] Implement `labrat_sk/planner.py`.
- [ ] Run prompt/schema tests.

## Task 5: Add Guarded Planner Tools

- [ ] Write failing tests for `read_domain`:
  - stores manifest;
  - sets phase to `domain_loaded`;
  - repeated reads overwrite harmlessly.
- [ ] Write failing tests for `resolve_experiment_design`:
  - rejects unknown runner;
  - rejects unknown evaluator;
  - accepts empty evaluator with script-local evaluator rationale;
  - rejects empty evaluator without script-local evaluator rationale;
  - rejects unknown script-local evaluator helper names;
  - rejects script-local evaluator helper declarations with empty rationale;
  - rejects unknown variable names;
  - rejects fewer than two conditions;
  - rejects duplicate condition IDs;
  - rejects missing independent variable in a condition;
  - rejects unknown statistic function;
  - rejects non-positive `replicates_per_condition`;
  - stores valid design and sets phase to `design_ready`.
- [ ] Write failing tests for `run_probe_runner`:
  - rejects unknown runner;
  - rejects missing required inputs;
  - constructs toy domain models from nested dictionaries;
  - calls the real toy runner;
  - stores `latest_runner_probe`;
  - returns success/failure without changing phase.
- [ ] Write failing tests for `run_probe_evaluator`:
  - rejects unknown evaluator;
  - rejects missing runner output when no latest runner probe exists;
  - accepts explicit runner output;
  - falls back to latest runner probe output;
  - adapts `list[Observation]` to first `.value`;
  - stores `latest_evaluator_probe`.
- [ ] Write failing tests for `save_script`:
  - rejects empty script;
  - overwrites current script;
  - runs checker internally;
  - allows declared script-local evaluator helpers;
  - rejects undeclared script-local evaluator helpers;
  - stores failed script and failed check result;
  - returns checker issues to the Planner;
  - sets phase to `script_ready` only when the checker passes.
- [ ] Implement `labrat_sk/planner_tools.py`.
- [ ] Run focused planner-tool tests.

## Task 6: Add The Guarded ReAct LangGraph

- [ ] Write failing tests for `route_after_planner`:
  - routes to tools when the latest AI message has tool calls;
  - routes to END when it does not.
- [ ] Write failing tests for `route_after_tools`.
- [ ] Write failing tests for `tools_node`:
  - dispatches known tools;
  - blocks unknown tools;
  - records visible tool events;
  - returns `ToolMessage` payloads.
- [ ] Write failing tests for a direct probe flow:
  - fake Planner calls `read_domain`;
  - fake Planner calls `run_probe_runner`;
  - fake Planner calls `run_probe_evaluator`;
  - fake Planner returns a final result message.
- [ ] Write failing tests for a script feedback loop:
  - fake Planner saves an unsafe script;
  - `save_script` returns checker errors;
  - fake Planner saves a revised safe script;
  - phase becomes `script_ready`;
  - the final assistant asks the user to press Execute.
- [ ] Implement `labrat_sk/graph.py`.
- [ ] Run graph tests.

## Task 7: Add Workflow Public API

- [ ] Write failing tests for `create_initial_labrat_session`.
- [ ] Write failing tests for `handle_labrat_command`:
  - chat command appends user message and runs graph;
  - generate script command runs Planner with command context;
  - execute command returns Stage 3 not-implemented feedback;
  - generate report command returns Stage 3 not-implemented feedback.
- [ ] Implement `labrat_sk/workflow.py`.
- [ ] Run workflow tests.

## Task 8: Connect Streamlit To Workflow State

- [ ] Write failing tests for Streamlit state helpers:
  - initialize Labrat session;
  - persist session across reruns;
  - update session after workflow command.
- [ ] Write failing tests for component rendering:
  - chat messages;
  - tool events;
  - current experiment design;
  - runner/evaluator probe summaries;
  - current script;
  - checker issues.
- [ ] Modify Streamlit app to call `labrat_sk.workflow`.
- [ ] Remove or disable the separate Calculate statistics action for the
  simplified Stage 3 flow.
- [ ] Ensure blocking UI wrappers show processing status during graph calls.
- [ ] Run Streamlit tests.

## Task 9: Final Stage 3 Verification

- [ ] Run focused tests:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk tests\labrat_streamlit -q
```

- [ ] Run lint:

```powershell
.venv\Scripts\python -m ruff check labrat_sk labrat_streamlit tests
```

- [ ] Run type checks:

```powershell
.venv\Scripts\python -m pyright labrat_sk labrat_streamlit tests
```

- [ ] Manually launch Streamlit:

```powershell
.venv\Scripts\python -m streamlit run labrat_streamlit\app.py
```

- [ ] Confirm in UI:
  - chat can call Planner;
  - domain can be loaded;
  - experiment design can be saved;
  - probes are visible;
  - script generation saves script;
  - checker feedback loops back to Planner;
  - checked script is visible;
  - user is asked to press Execute;
  - Execute is clearly not implemented in Stage 3.

## Stage 3 Review Checkpoint

Pause after Stage 3 implementation. The user should review:

- simplified tool contract;
- generated code quality;
- checker feedback quality;
- Streamlit event visualization;
- whether Stage 4 should implement checked-script execution next.
