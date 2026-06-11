# Labrat-SK Streamlit MVP Design

## Status

Accepted design, revised for the simplified Stage 3 Planner contract.

## Summary

`labrat-sk` is a minimal Streamlit and LangGraph application for designing and
preparing experiments over a typed stochastic domain. The MVP uses the
hardwired `toy_math_domain` and a Planner LLM. The Planner reads the annotated
domain, resolves one complete experiment design, runs controlled probes when
useful, writes a Python experiment script, and saves that script through a
guarded backend tool.

The saved script owns the full experiment logic: running trials, collecting
observations, and computing statistics. Later execution still requires an
explicit user action. The Planner may not execute the checked script itself.

## Goals

- Provide a Streamlit UI for chat-centered experiment design.
- Represent the domain through a compact `DomainManifest`.
- Let the Planner use a small ReAct tool set.
- Keep the backend domain-agnostic.
- Run small probes through real approved domain functions.
- Let the Planner write scripts itself.
- Check saved scripts with deterministic safety checks.
- Feed checker errors back to the same Planner LLM for revision.
- Keep workflow state minimal and understandable.
- Show every Planner tool call in the UI.
- Reuse existing LLM client infrastructure while keeping Labrat settings
  separate.
- Add lightweight LangSmith integration for graph/tool traces.

## Non-Goals

- No external domain upload in the MVP.
- No arbitrary imports or direct network/file/process calls from generated
  scripts.
- No backend script generator.
- No separate reviewer LLM role.
- No separate deterministic statistics node in the simplified design.
- No strict output-shape checker for `trial_results`, `observations`, and
  `statistics` in the first checker pass.
- No persistence or run history in the MVP.

## Package Layout

```text
labrat_sk/
  __init__.py
  models.py
  manifest.py
  domain.py
  statistics.py
  settings.py
  tracing.py
  planner.py
  planner_tools.py
  graph.py
  workflow.py

labrat_streamlit/
  app.py
  components.py
  state.py
  styles.css

prompts/
  labrat_planner_stage3.md
```

Dependency direction:

```text
toy_math_domain
  -> exposes domain registries

labrat_sk.domain
  -> loads hardwired toy runtime for MVP

labrat_sk.manifest
  -> builds DomainManifest from runtime and annotations

labrat_sk.statistics
  -> provides Labrat-owned statistic functions and Planner-facing metadata

labrat_sk.planner_tools
  -> validates/stores design, probes runtime, saves/checks scripts

labrat_sk.graph
  -> owns Planner/tool loop

labrat_sk.workflow
  -> public API for UI

labrat_streamlit
  -> renders state and calls workflow API
```

## Domain Interface

The MVP domain is hardwired to `toy_math_domain`.

`toy_math_domain` must expose:

```python
LABRAT_MODELS
LABRAT_FUNCTIONS
LABRAT_DOMAIN_DESCRIPTION
```

Labrat turns these into:

- model schemas;
- variable manifests with human-readable labels;
- function manifests with role candidates;
- a compact domain description for the Planner.

Future external domain manifests are explicit future work. The Stage 3 design
should not assume upload support, but it should avoid toy-domain-specific
shortcuts in the Planner tools.

## Manifest Annotation Model

Variable references use domain names, not generated IDs.

Example:

```python
VariableManifest(
    name="presentation.wording",
    label="Presentation wording",
    source="ProblemPresentation.wording",
    type_name="Literal[plain, word_problem]",
    role_candidates=["independent", "control"],
    allowed_values=["plain", "word_problem"],
)
```

Field intent:

- `name`: stable manifest variable name used by tools and scripts.
- `label`: human-readable description for UI and Planner.
- `source`: domain source path, not annotation author.
- `type_name`: compact type hint for Planner.
- `role_candidates`: possible experimental roles. The Planner selects actual
  roles in `resolve_experiment_design`.
- `allowed_values`: optional finite allowed values. Empty means the Planner
  must infer/propose concrete values from type/schema/context.

Function roles also carry labels. They may be written by a human or generated
by an LLM, but the manifest stores only the resulting label and role candidates.

## Settings

Labrat gets its own settings section. It may reuse shared LLM client
infrastructure, but Labrat-specific settings must not be mixed into Character
Lab settings.

Settings include:

- Planner provider/model;
- prompt path;
- max graph loop iterations;
- max probe calls;
- max script save attempts;
- LangSmith enabled flag;
- LangSmith project/session naming options.

## LangSmith Observability

Use standard LangGraph/LangChain tracing where possible. Keep the implementation
lightweight:

- one LangSmith project for Labrat;
- one run/session tag per Labrat session;
- graph node names visible;
- tool names visible;
- sanitized payloads for scripts and probe outputs when necessary.

Suggested names:

```text
project: labrat-sk
session tag: labrat.session.<session_id>
tool tags:
  read_domain
  resolve_experiment_design
  run_probe_runner
  run_probe_evaluator
  save_script
```

No custom LangSmith directory abstraction is needed in code. Use project name,
run names, tags, and metadata.

## Framework Choice

Use LangGraph, not a plain LangChain chain.

Reason:

- the workflow is a small state machine;
- tool calls can repeat;
- script checker feedback loops back to the Planner;
- execution feedback will later loop back to the Planner;
- UI needs visible node/tool events.

The graph should be simple:

```text
START
  -> planner

planner
  -> tools if the Planner emitted tool calls
  -> END_TURN otherwise

tools
  -> planner
```

Router helpers such as `route_after_planner` and `route_after_tools` are allowed
but must remain routing helpers only. They should not contain domain logic,
experiment logic, or script repair logic.

## Planner Workflow

The Planner is a ReAct-style LLM node. Every Planner turn receives:

- current user message or UI command;
- recent chat/tool history;
- compact current workflow state;
- domain manifest if loaded;
- available tool schemas;
- latest tool results.

There is no `retrieve_current_state` tool. State is injected automatically on
every Planner turn.

LLM-facing tools:

```text
read_domain
resolve_experiment_design
run_probe_runner
run_probe_evaluator
save_script
```

Removed or internalized:

```text
select_variables -> merged into resolve_experiment_design
define_conditions -> merged into resolve_experiment_design
select_statistic_function -> merged into resolve_experiment_design
construct_probe_input -> merged into probe tools
check_script -> internal to save_script
generate_script -> Planner behavior, not a tool
retrieve_current_state -> automatic prompt state
```

Usual script-preparation flow:

1. Read the domain.
2. Resolve the full experiment design.
3. Run one or more probes when useful.
4. Planner writes the full script.
5. Planner calls `save_script`.
6. `save_script` stores the script and runs the checker internally.
7. If checking fails, checker errors return to the Planner.
8. Planner writes a revised script and calls `save_script` again.
9. When checking passes, the Planner tells the user the script is ready and asks
   them to press Execute.

This is guidance, not a rigid chain. The Planner may ask questions, propose
alternatives, reread the domain, revise the design, or run more probes.

## Workflow State

Keep workflow state small.

```python
phase: Literal[
    "new",
    "domain_loaded",
    "design_ready",
    "script_ready",
    "blocked",
]
```

Durable state:

```text
domain_manifest
experiment_design
current_script
latest_script_check
```

Scratch/debug state:

```text
latest_runner_probe
latest_evaluator_probe
```

Counters:

```text
loop_iteration_count
script_save_attempts
checker_feedback_count
execution_feedback_count
probe_call_count
```

Avoid duplicated lifecycle statuses inside stored objects. Stored objects are
mostly factual. Result objects may have factual fields such as `success`,
`error`, `passed`, and `issues`.

## Experiment Design

`resolve_experiment_design` stores one complete design atomically.

Required fields:

```python
class ConditionDefinition(BaseModel):
    condition_id: str
    label: str
    values: dict[str, ManifestScalar]
    rationale: str = ""


class ExperimentDesign(BaseModel):
    hypothesis: str
    selected_runner_name: str
    selected_evaluator_name: str
    script_local_evaluator_rationale: str = ""
    script_local_evaluator_helpers: list[ScriptLocalEvaluatorHelper] = []
    selected_independent_variable_name: str
    selected_control_variable_names: list[str]
    control_values: dict[str, ManifestScalar]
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
- condition IDs are generated by the Planner and unique within the design;
- `values` maps variable names to condition values;
- `control_values` maps selected control variable names to fixed values;
- `replicates_per_condition` is selected by the Planner. The prompt recommends
  `3` for exploratory MVP work unless the user asks otherwise.

The tool deterministically validates names and values against the manifest and
runtime registries. It does not apply hidden defaults.

Script-local evaluator helper declarations:

```python
class ScriptLocalEvaluatorHelper(BaseModel):
    name: str
    rationale: str
```

Allowed helper names are intentionally small:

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

Comparisons such as `==`, `!=`, `<`, `<=`, `>`, `>=` and boolean combinations
with `and`, `or`, and `not` are normal Python syntax and do not require helper
declarations. The checker uses soft enforcement: it verifies that helper calls
and methods in this evaluator permission list are declared in the active
design, but it does not prove they are used only in observation derivation.
The prompt requires the Planner to keep these helpers in script-local evaluator
logic only.

## Probes

Probe tools are Planner tools because the Planner may need small controlled
calls before writing the final script.

Probe tools call approved functions directly through `DomainRuntime`. They do
not use generated Python code or `exec`.

`run_probe_runner`:

- input: runner name and fully initialized input values;
- validates runner existence and required inputs;
- constructs domain model objects when needed;
- calls the real approved runner;
- stores latest runner probe scratch result;
- returns serialized output, success, and error.

`run_probe_evaluator`:

- input: evaluator name and either explicit runner output or the latest runner
  probe output;
- validates evaluator existence;
- calls the real approved evaluator;
- adapts `list[Observation]` to the first observation's `.value`;
- stores latest evaluator probe scratch result;
- returns serialized output, adapted observation, success, and error.

Evaluator probes are available only for approved domain evaluator functions.
When the design uses script-local evaluator logic, the Planner may still probe
the runner, but it cannot use `run_probe_evaluator` for that local logic.

Probe results are visible in chat and useful for design. They are not final
experiment evidence unless the saved script independently produces matching
data.

## Script Generation And Saving

Script generation is Planner behavior. The backend does not generate scripts.

When the user asks to generate a script, the Planner writes the script text and
calls:

```text
save_script(script=..., rationale=...)
```

`save_script`:

- overwrites the current script slot;
- stores the script even if checking fails;
- runs the checker internally;
- stores `latest_script_check`;
- returns checker issues to the Planner if checking fails;
- sets phase to `script_ready` only when checking passes.

There is no LLM-facing `check_script` tool.

The saved script should create and fill:

```python
trial_results
observations
statistics
```

The script runs each condition for `replicates_per_condition`, calls the
selected runner, derives observations through either the selected domain
evaluator or script-local evaluator logic, collects observations, and calls the
selected statistic function. It must not write the final report.

## Script Checker

The first checker is conservative but intentionally minimal.

MVP checks:

- valid Python syntax;
- no imports;
- no unknown calls where practical;
- no dynamic execution APIs;
- no file/process/network builtins;
- no reflection APIs;
- bounded `for` loops only;
- approved constructors and functions only where practical.

Allowed shape:

```text
assignments
list and dict literals
bounded for loops
simple if / elif / else
approved model construction
approved runner/evaluator/statistic calls
declared script-local evaluator helper calls and methods
basic list/dict operations
subscript access
approved attribute access such as Observation.value
```

Rejected features:

```text
imports
unknown names when detectable
unknown function calls when detectable
dunder access
eval/exec/open/compile/input
globals/locals/vars
getattr/setattr/delattr/dir
__import__
unbounded while
user-defined functions/classes/lambdas
try/except that hides failures
direct file/process/network calls
```

Future checker hardening:

- require `trial_results`;
- require `observations`;
- require `statistics`;
- validate output shapes after execution;
- validate condition-key coverage.

## Restricted Execution

Actual script execution is a later stage and must be triggered by an explicit
user action.

When implemented, execution should:

- run only checked scripts;
- use a restricted namespace;
- expose approved model constructors;
- expose approved runner/evaluator/statistic functions;
- allow declared script-local evaluator helpers only through the checked script
  sandbox rules;
- expose only safe builtins needed for generated scripts;
- return execution errors to the Planner for a revised script;
- stop after a revised script is checked and ask the user to press Execute
  again.

Since statistics are computed inside the script, there is no separate statistics
calculation node in the simplified design.

## Statistics

The Planner selects one statistic function as part of
`resolve_experiment_design`.

Statistic functions are Labrat-owned, not domain-owned. They are not part of
`DomainRuntime` or `DomainManifest`.

```python
class StatisticFunction(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    accepted_observation_types: list[Literal["bool", "int", "float"]]
    function: Callable[[dict[str, list[bool | int | float]]], Any]
```

The Planner receives:

```python
[
    item.model_dump(mode="json", exclude={"function"})
    for item in STATISTIC_FUNCTIONS
]
```

The saved script calls that statistic function after collecting observations.
The backend does not compute statistics in a separate post-processing stage.

Statistic metadata still matters because the Planner needs names,
descriptions, and accepted observation type hints when designing the
experiment. Type compatibility can be hardened later when evaluator metadata
and script-local evaluator metadata are more reliable.

## Analyser

The analyser is future work. It should receive:

- hypothesis;
- experiment design;
- script-produced `statistics`;
- limitations;
- execution metadata.

It must not recompute statistics.

## Streamlit UI

The Streamlit UI is the first user-facing surface.

It should provide:

- chat history;
- fixed-height scrollable chat area;
- chat input directly under chat;
- visible tool events;
- current domain/design/script/checker panels;
- probe result summaries;
- action buttons for supported workflow actions.

Stage 3 actions:

```text
Generate script
Execute
Generate report
```

`Generate script` is Planner-mediated. It lets the Planner complete missing
design/probe work, write a script, and call `save_script`.

`Execute` remains user-command driven and may be a Stage 3 stub until checked
script execution is implemented.

There is no separate `Calculate statistics` action in the simplified design.
Statistics are produced by the script when execution is implemented.

The UI must not duplicate Planner, checker, runner, execution, or report logic.

## Blocking Operations

Streamlit v1 may block while LangGraph, LLM calls, probes, script saving,
checking, or later execution runs. Every blocking action must show a processing
indicator.

Suggested labels:

```text
Planner chat -> Thinking...
Read domain -> Loading domain...
Resolve experiment design -> Saving experiment design...
Run probe runner -> Running probe...
Run probe evaluator -> Evaluating probe...
Save script -> Saving and checking script...
Execute -> Executing checked script...
Generate report -> Generating report...
```

The wrapper should be unified so the same pattern is used for chat, tool calls,
and later execution.

## Tool Call Visualization

Every Planner tool call is visible in the UI as an event.

Visible events should cover:

```text
read_domain
resolve_experiment_design
run_probe_runner
run_probe_evaluator
save_script
internal checker result from save_script
```

Tool events should include:

- started;
- completed;
- error or blocked;
- compact summary;
- expandable JSON payload when useful.

## Error Handling

Failure cases:

- domain not loadable;
- design does not map to manifest;
- probe runner fails;
- probe evaluator fails;
- Planner saves unsafe script;
- checker rejects script;
- Planner cannot produce a checked script within retry limit;
- later script execution raises;
- later script execution does not produce usable output;
- later report generation fails.

Rules:

- tool failures return structured feedback to the Planner;
- checker failures loop back into the Planner up to retry limits;
- execution failures loop back into the Planner for a revised script;
- a revised script must be checked;
- the graph must stop and ask for Execute again after revision;
- the UI must show the failed tool/action and concise reason.

## Testing

Backend tests:

- manifest model behavior;
- domain runtime loading;
- setting parsing;
- LangSmith config;
- statistic metadata listing;
- Planner prompt rendering;
- tool schema generation;
- `read_domain`;
- `resolve_experiment_design`;
- `run_probe_runner`;
- `run_probe_evaluator`;
- `save_script` and internal checker;
- graph routing;
- graph tool loop;
- checker feedback loop;
- workflow public API.

Streamlit tests:

- state initialization;
- command dispatch;
- chat rendering;
- tool event rendering;
- script rendering;
- checker issue rendering;
- processing indicators;
- action visibility.

Acceptance tests:

- user can load/read domain;
- user can chat with Planner;
- Planner can save a valid experiment design;
- Planner can run a runner probe;
- Planner can run an evaluator probe;
- Planner can save a script;
- checker failure returns to Planner;
- corrected script can become ready;
- UI shows checked script and asks user to press Execute.

## Implementation Order

1. Streamlit shell.
2. Domain manifest and runtime.
3. Simplified Planner graph with probes and `save_script`.
4. Checked-script execution.
5. Execution-output validation and hardened checker.
6. Report/analyser.
7. External domain manifests.

## Open Future Work

- External manifest loading.
- Multiple runners/evaluators in one experiment.
- Multiple independent variables.
- Persisted run history.
- Strict script output-shape validation.
- Richer statistics metadata.
- Full analyser LLM integration.
- Async/nonblocking Streamlit backend.
