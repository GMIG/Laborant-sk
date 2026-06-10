# Labrat-SK Streamlit MVP Design

## Status

Approved design direction for specification and implementation planning.

## Summary

Build **labrat-sk** as a Streamlit-first agentic experiment designer for a
typed stochastic domain. The first implementation is user-facing through
Streamlit only. It does not include a CLI.

The v1 domain is hardwired to the existing `toy_math_domain`, but the backend
must be shaped around a generic `DomainRuntime` so future domain loading is a
new loader rather than a rewrite. The Planner reads the domain manifest,
resolves the user's hypothesis against available variables and functions,
probes the domain, tests the evaluator, generates real Python experiment code
with an LLM, checks that code, feeds checker or execution failures back into
the same Planner LLM loop,
executes checked code in a restricted namespace after explicit user action,
computes deterministic statistics, and asks an analyser LLM to write a cautious
report.

## Goals

- Provide a single-page Streamlit app where the Planner chat is the primary
  interface.
- Keep backend logic in pure `labrat_sk` modules and keep Streamlit thin.
- Hardwire the first domain to `toy_math_domain`.
- Add an explicit Labrat interface to `toy_math_domain` through model/function
  registries and a domain description.
- Build a `DomainRuntime` abstraction containing a manifest and executable
  registries.
- Use deterministic toy-domain annotation in v1.
- Use real LLM script generation only; no template or hybrid script generator.
- Require Planner hypothesis resolution before variable selection and script
  generation.
- Support Planner probes in v1.
- Automatically retry failed script generation/checking through the same
  Planner LLM prompt, with failed script and checker issues included.
- Execute only scripts that pass the deterministic checker.
- Allow repeated execution of the active checked script, overwriting active
  results.
- Compute statistics deterministically in Python.
- Use an analyser LLM only to explain computed statistics, not to recompute
  them.
- Visualize every backend tool call in the Streamlit chat.
- Add Labrat-owned settings while reusing existing `char_lab` LLM client
  construction.

## Non-Goals

- No CLI entrypoint in the first implementation.
- No manifest upload in v1.
- No external Python module loading in v1.
- No external subprocess or CLI domain backend in v1.
- No persistence, database, run history, or result reuse.
- No Character Lab execution in v1.
- No deterministic script templates.
- No separate reviewer LLM role in v1.
- No advanced statistical framework.
- No production-grade sandboxing claim.

## Package Layout

Create two new packages:

```text
labrat_sk/
  __init__.py
  settings.py
  models.py
  domain.py
  manifest.py
  graph.py
  tracing.py
  statistics.py
  planner.py
  probes.py
  script_checker.py
  script_runner.py
  analyser.py
  workflow.py

labrat_streamlit/
  __init__.py
  app.py
  state.py
  components.py
```

Modify `toy_math_domain` only to expose the Labrat domain interface:

```text
LABRAT_MODELS
LABRAT_FUNCTIONS
LABRAT_DOMAIN_DESCRIPTION
```

Do not put Labrat planner, checker, runner, statistics, or UI logic inside
`toy_math_domain`.

## Dependency Direction

```text
labrat_streamlit -> labrat_sk -> char_lab llm/config support
labrat_sk        -> toy_math_domain only in the v1 domain loader
toy_math_domain  -> no dependency on labrat_sk
char_lab         -> no dependency on labrat_sk or labrat_streamlit
```

Only `labrat_sk.domain.load_toy_math_domain_runtime()` should import
`toy_math_domain`. Downstream Planner, probe, checker, runner, statistics, and
analyser modules consume a `DomainRuntime` and must not import the demo domain
directly.

## Toy Domain Interface

`toy_math_domain` should expose:

```python
LABRAT_MODELS = {
    "ArithmeticOperation": ArithmeticOperation,
    "ProblemPresentation": ProblemPresentation,
    "MathModelResult": MathModelResult,
}

LABRAT_FUNCTIONS = {
    "run_math_model": run_math_model,
    "evaluate_exact_answer": evaluate_exact_answer,
    "evaluate_format_compliance": evaluate_format_compliance,
}

LABRAT_DOMAIN_DESCRIPTION = (
    "This domain tests a language model on simple arithmetic tasks..."
)
```

These registries are the narrow interface Labrat may see and call. Labrat does
not scan the repository and does not infer which symbols are approved.

## Domain Runtime

`DomainRuntime` contains:

```text
domain_manifest
model_registry
function_registry
statistic_registry
```

The v1 loader is:

```text
load_toy_math_domain_runtime()
```

It builds a raw manifest from the explicit toy registries, applies the
deterministic toy annotation overlay, merges both into a domain manifest, and
returns executable registries for approved constructors and functions.

Future loading work should be implemented as new loaders:

- prepared manifest upload or display: small future task;
- local Python module exposing `LABRAT_MODELS` and `LABRAT_FUNCTIONS`: medium
  future task;
- external domain backend through subprocess or CLI protocol: large future
  task.

## Labrat Models

`labrat_sk.models` owns Labrat contracts. These should not be added to
`char_lab.models.py`.

Core contracts:

```text
RawManifest
ModelManifest
FunctionManifest
AnnotationOverlay
DomainManifest
DomainRuntime
PlannerProposal
PlannerWorkflowStatus
ProbeResult
CheckerIssue
CheckerResult
ExecutionResult
StatisticResult
LabratToolEvent
LabratChatMessage
LabratSessionState
```

The model set can be adjusted during implementation if tests reveal a cleaner
split, but ownership stays inside `labrat_sk`.

### Manifest Annotation Model

`RawManifest` is the mechanically extracted domain shape. It is built from the
explicit domain registries and contains approved model and function signatures.
It does not infer experiment semantics.

`AnnotationOverlay` adds human-, deterministic-, or future LLM-authored
semantic hints on top of the raw shape. The overlay must not assign final
experiment roles. It provides role candidates that the Planner resolves for a
specific hypothesis.

Variable annotations use:

```text
variable_id: stable Labrat ID
label: short display name
description: human-readable explanation
domain_path: target in the raw manifest, such as ProblemPresentation.wording
type_name: readable type string
role_candidates: independent, control, or both
allowed_values: explicit closed value set, or null for open values
provenance: human, deterministic, or llm
```

`domain_path` is the annotated domain target. It is not annotation provenance.
Provenance is a separate field.

Function annotations use:

```text
function_name: target function in RawManifest
label: short display name
description: human-readable explanation
role_candidates: runner, evaluator, helper
provenance: human, deterministic, or llm
```

`DomainManifest` combines the raw model/function manifests with variable
annotations and function annotations. The Planner later selects final
independent variables, control variables, runners, and evaluators for the
active hypothesis.

## Settings

Labrat has its own settings section in `settings.json`, while LLM construction
reuses `char_lab.llm.client.build_chat_model(...)`.

Shape:

```json
{
  "labrat": {
    "planner": {
      "provider": "openrouter",
      "model": "openai/gpt-4.1-mini",
      "temperature": 0.2,
      "max_tokens": 3000,
      "timeout_seconds": 60
    },
    "analyser": {
      "provider": "openrouter",
      "model": "openai/gpt-4.1-mini",
      "temperature": 0.2,
      "max_tokens": 1200,
      "timeout_seconds": 60
    },
    "script_feedback_retries": 2,
    "max_probe_calls": 4,
    "max_script_loop_depth": 3,
    "max_loop_iterations": 20,
    "langsmith": {
      "enabled": false,
      "project": "labrat-sk-dev",
      "tags": ["labrat-sk", "toy_math_domain"],
      "include_generated_script": true,
      "include_trial_results": true
    }
  }
}
```

There is no separate reviewer role in v1. Script feedback uses the Planner LLM
settings and prompt path.

The deterministic toy annotation overlay means v1 does not need an annotation
LLM role. LLM-based annotation is future work.

LangSmith API keys are environment-only. Do not write them to `settings.json`.
Use:

```text
LANGSMITH_API_KEY
LANGSMITH_TRACING=true
```

When `labrat.langsmith.enabled` is false, Labrat should run normally without
LangSmith tracing and without requiring these environment variables.

## Framework Choice

Use **LangGraph** for the Labrat state machine, routing, retries, and tool
execution loop. Use **LangChain** underneath for message classes, chat model
wrappers, and structured tool-call conventions.

```text
LangGraph = workflow state, node routing, gates, retry loops
LangChain = LLM messages, chat models, tool schemas
```

The first implementation should use one top-level LangGraph rather than
separate disconnected graphs. The Planner chat, tool calls, script checking,
execution, statistics, and reporting all share one `LabratSessionState`, and
Streamlit should receive visible events from the same workflow.

`labrat_sk.graph` owns graph construction and routing. `labrat_sk.workflow`
owns thin public helpers that Streamlit can call, such as "send chat message",
"generate script", "execute", "calculate statistics", and "generate report".

## LangSmith Observability

LangSmith integration is in scope for v1 as lightweight LangGraph-native
observability only.

Included:

```text
LangGraph trace capture
LangChain chat model call traces
Labrat graph node names in traces
Labrat tool-call spans where LangGraph does not capture enough detail
project-level routing
run names
tags
metadata
```

Not included in v1:

```text
Streamlit user feedback capture
LangSmith datasets
LangSmith evaluations
LangSmith prompt management
LangSmith-hosted deployment
custom local trace database
```

Use one LangSmith project for the MVP:

```text
labrat-sk-dev
```

This maps the requested "project directory with run directories inside" to
LangSmith's native model:

```text
LangSmith project = labrat-sk-dev
top-level traces = user turns and workflow commands
child runs = graph nodes, tool calls, and LLM calls
```

Top-level run names should be stable and readable:

```text
labrat.session.<session_id>.turn.<turn_index>
labrat.session.<session_id>.generate_script.<attempt>
labrat.session.<session_id>.execute.<attempt>
labrat.session.<session_id>.statistics.<attempt>
labrat.session.<session_id>.report.<attempt>
```

Child runs should come from LangGraph node names and LangChain chat model calls.
Where a backend function is not naturally captured, wrap it through
`labrat_sk.tracing` so it appears as a child span with a useful name.

Standard tags:

```text
labrat-sk
toy_math_domain
streamlit
planner
langgraph
```

Standard metadata:

```text
session_id
turn_index
active_hypothesis_id
domain_id
script_attempt
checker_feedback_count
execution_attempt
execution_feedback_count
selected_runner_id
selected_evaluator_id
selected_statistic_function_id
```

Generated scripts and trial results may be sensitive or noisy. The settings
control whether they are included in trace metadata or outputs:

```text
include_generated_script
include_trial_results
```

When either setting is false, Labrat should trace a compact summary instead of
the full payload.

`labrat_sk.tracing` owns this integration. Responsibilities:

```text
read Labrat LangSmith settings
build RunnableConfig for graph invocations
set run_name
set tags
set metadata
provide no-op behavior when disabled
provide small helpers for optional custom child spans
sanitize generated script and trial-result payloads according to settings
```

`labrat_sk.workflow` should call `labrat_sk.tracing` before invoking the graph
and pass the returned config into LangGraph. Do not scatter LangSmith
environment handling, tags, or run naming across planner, checker, runner, or
Streamlit modules.

## Planner Workflow

The Planner is not a general chatbot. It is the main LLM decision node inside
one top-level LangGraph. It reads graph state and either asks the user a
question, responds normally, or requests one controlled backend tool call.

Core graph shape:

```text
START
  -> ensure_domain_loaded
  -> planner_chat
  -> planner_router
```

The graph runs until it reaches `END_TURN`, then Streamlit waits for the next
user message or button action.

Node roles:

```text
LLM node:
  planner_chat

Router nodes:
  planner_router
  tool_permission_router
  check_router
  execution_router

Planner tool nodes:
  read_domain
  resolve_hypothesis
  select_variables
  define_conditions
  construct_probe_input
  run_probe
  analyse_probe
  test_evaluator
  adapt_evaluator_output
  generate_script
  check_script

User-command nodes:
  execute_checked_script
  calculate_statistics
  generate_report

State/update nodes:
  store_tool_result
  mark_script_ready
  append_checker_feedback_to_planner_context
  append_execution_feedback_to_planner_context
  append_blocked_tool_feedback

Stop node:
  END_TURN
```

`resolve_hypothesis`, `select_variables`, and `define_conditions` are Planner
tool calls even though they are semantic operations. They run through
controlled backend functions with typed inputs and typed outputs, store
structured results in graph state, and emit visible tool events. The Planner
decides when to call them; the graph records their results.

Actual experiment execution is different from probe execution. Probe execution
is a Planner tool because the Planner needs small controlled calls to understand
the domain. Actual checked-script execution is not a Planner tool. It is a
user-command graph node that runs only after Streamlit or another user-facing
caller submits an explicit Execute request.

The Planner must complete this required workflow before script generation can
be accepted:

1. Read `DomainManifest`.
2. Resolve the user's hypothesis against the domain.
3. Ask clarifying questions or propose alternatives if the hypothesis does not
   map to available models, fields, functions, evaluators, and statistics.
4. Select control variables and the independent variable.
5. Define at least two conditions.
6. Run one approved domain probe for a condition.
7. Analyse the probe result in chat.
8. Test the selected evaluator on that probe result.
9. Confirm evaluator output can adapt to a scalar observation.
10. Generate the experiment script.
11. Check the script and feed failures back to the Planner LLM if needed.

The graph should not hardwire a one-pass chain such as
`select_variables -> define_conditions -> run_probe`. The Planner may need to
call these tools multiple times after failed probes, evaluator mismatch, or user
clarification. The graph enforces prerequisites and retry limits, while the
Planner chooses the next valid tool.

Router behavior:

```text
planner_router:
  no tool call + needs user input -> END_TURN
  no tool call + normal assistant response -> END_TURN
  Planner tool call requested -> tool_permission_router

tool_permission_router:
  allowed -> selected tool node
  blocked -> append_blocked_tool_feedback -> planner_chat

store_tool_result:
  ordinary tool result -> planner_chat
```

The `tool_permission_router` is the workflow and policy gate between a Planner
tool request and runtime execution. It prevents the LLM from skipping required
stages, exceeding retry/probe limits, calling unavailable IDs, or executing
without explicit user action.

Generation gate:

```text
generate_script requires:
  domain_status == ready
  hypothesis_status == resolved
  variable_status == selected
  condition_status == defined
  probe_status == succeeded
  evaluator_status == scalar_ok
```

Execution gate:

```text
execute_checked_script requires:
  script_status == checked
  explicit user execute request
```

The gate routes to `execute_checked_script`; the Planner LLM cannot invoke this
node as a tool.

Statistics and report gates:

```text
calculate_statistics requires:
  execution_status == completed
  valid observations

generate_report requires:
  statistics_status == calculated
```

Important status fields:

```text
domain_status: unloaded | ready | error
hypothesis_status: empty | unresolved | needs_user_clarification | resolved
variable_status: not_selected | selected | needs_revision
condition_status: not_defined | defined | needs_revision
probe_status: not_run | running | failed | succeeded
evaluator_status: not_tested | failed | scalar_ok | scalar_invalid
script_status: none | generated | check_failed | checked
execution_status: not_run | running | failed | completed
statistics_status: not_calculated | failed | calculated
report_status: not_generated | failed | generated
```

Retry counters:

```text
script_generation_attempts
checker_feedback_count
execution_feedback_count
probe_call_count
```

## Hypothesis Resolution

When a hypothesis is ambiguous, unsupported, or mismatched, the Planner should:

1. Compare it against `DomainManifest`.
2. Identify which parts map to available models, fields, functions,
   evaluators, or statistics.
3. Identify which parts do not map.
4. Ask targeted clarification questions.
5. Propose alternative testable hypotheses using available domain
   capabilities.
6. Wait for user refinement before proceeding.

Example behavior:

```text
User: Test whether the model understands emotional pressure.

Planner: This toy math domain has no emotional-pressure variable or evaluator.
Possible alternatives:
1. Test whether word_problem wording reduces exact-answer accuracy.
2. Test whether JSON answer format reduces format compliance.
3. Test whether distractor text reduces exact-answer accuracy.
Which direction should we use?
```

The Planner proceeds only after the active hypothesis maps to:

```text
independent variable
conditions
runner
evaluator
statistic function
control variables
```

## Probes

Probe support is in scope for v1.

Allowed probe actions:

```text
construct approved model
call approved domain runner/helper
call approved evaluator
adapt evaluator output to scalar
record probe result
```

Probe results are visible in chat and kept in Planner state. Probe results are
not final experiment evidence and are not included in final statistics unless
the generated experiment script independently produces matching observations.

## Script Generation

Script generation is real Planner LLM generation only.

No deterministic template generator or proposal-to-template fallback is allowed
in v1. The Planner LLM receives:

```text
DomainManifest
current chat history
active hypothesis
selected variables and conditions
selected runner
selected evaluator
selected statistic function
probe summaries
checker issues after failed checks
failed script after failed checks
previous conversation
```

The generated script must fill:

```python
trial_results = []
observations = {}
```

`trial_results` stores raw domain results. `observations` is a dictionary:

```text
dict[str, list[bool | int | float]]
```

The dictionary key is the condition ID.

The script must not compute statistics and must not generate the report.

## Script Check And Planner Feedback Loop

When a script is generated:

1. Store and show the script.
2. Run the deterministic checker immediately.
3. If the checker passes, mark the script checked.
4. If the checker fails, append checker feedback to Planner context.
5. Include the failed script, checker issues, workflow state, and previous
   conversation in the next Planner prompt.
6. Return to `planner_chat`.
7. Let the Planner LLM generate a revised script attempt.
8. Check the revised script.
9. Repeat until the script passes or `script_feedback_retries` is exhausted.
10. Block execution if the final checker result still fails.

Planner returns no script is treated as a retryable generation failure. The
Planner is automatically prompted again with the failure reason and current
workflow state.

There is no separate `reviewer.py` role in v1.
There is also no deterministic `repair_script` tool. The failed script and
structured feedback are returned to the Planner LLM, and the Planner generates
the next script attempt.

Script check routing:

```text
check_script:
  passed -> mark_script_ready -> planner_chat -> END_TURN
  failed + retries left -> append_checker_feedback_to_planner_context -> planner_chat
  failed + no retries -> planner_chat -> END_TURN
```

## Script Checker

The checker is AST-based and conservative. It should validate normal readable
Python while rejecting unsafe or out-of-contract behavior.

Allowed script shape:

```text
assignments
list and dict literals
for loops
bounded range loops
nested for loops within configured depth
simple if / elif / else
approved model construction
approved domain function calls
approved evaluator calls
list append for trial_results
list append for observations[condition]
subscript access such as obs[0]
attribute access only for approved data fields such as Observation.value
```

`for` is allowed syntax, not a namespace item. The checker validates that every
loop is bounded, such as:

```python
for wording in ["plain", "word_problem"]:
    ...

for replicate_index in range(3):
    ...
```

Rejected script features:

```text
imports
unknown names
unknown function calls
unknown constructors
dunder access
file/process/network builtins
eval/exec/open/compile/input
globals/locals/vars
getattr/setattr/delattr/dir
__import__
unbounded while
user-defined functions/classes/lambdas
try/except that hides failures
statistics or report generation inside script
missing trial_results
missing observations
non-dict observations setup
fewer than two condition keys when statically knowable
```

Checker output is structured as `CheckerResult` and `CheckerIssue` objects so
the Planner can generate a revised script using precise feedback.

## Restricted Runner

The runner executes checked code through in-process `exec` with a restricted
namespace.

Allowed runtime names:

```text
approved model constructors
approved domain functions
approved evaluator functions
range
len
enumerate
zip
str
int
float
bool
list
dict
```

Additional safe builtins may be added only when tests show they are needed for
generated scripts and the checker explicitly validates them.

The runner extracts `trial_results` and `observations` after execution,
validates their shape, and returns `ExecutionResult`.

If execution raises or output variables are invalid, the runner returns a failed
execution result and the graph routes to
`append_execution_feedback_to_planner_context`, then back to `planner_chat`.
The Planner receives the failed script, execution error, output-shape problem,
current workflow state, and previous conversation. It may then generate a
revised script attempt, which must pass `check_script` and be marked ready.
The graph must then stop at `END_TURN` and ask the user to press Execute again.
It must not automatically re-execute a revised script after execution feedback.
The workflow does not proceed to statistics until a user-requested execution
succeeds with valid observations.

Execution routing:

```text
execute_checked_script:
  success -> planner_chat -> END_TURN
  failed + retries left -> append_execution_feedback_to_planner_context -> planner_chat
  failed + no retries -> planner_chat -> END_TURN
```

## Evaluator Scalar Adaptation

Labrat adapts evaluator returns into scalar observations without changing
`toy_math_domain`.

Rules:

```text
bool/int/float -> direct final scalar
Observation -> Observation.value
list[Observation] -> first Observation.value
```

Final experiment observations accept only:

```text
bool | int | float
```

String values may appear in probe output but are rejected for final
`observations`.

For the current toy evaluators, Labrat should extract the first observation's
`.value`.

## Statistics

V1 statistic functions:

```text
boolean_rate_by_condition
numeric_mean_by_condition
numeric_summary_by_condition
```

Statistics run after successful execution and process:

```text
dict[str, list[bool | int | float]]
```

The selected statistic function must be compatible with the selected evaluator
output type. Statistics are deterministic Python computations, not LLM calls.

Repeated execution is allowed. Each execution overwrites active:

```text
trial_results
observations
statistic_result
report
```

## Analyser

The analyser LLM receives:

```text
hypothesis
PlannerProposal
selected independent variable
conditions
selected runner
selected evaluator
selected statistic function
observations
computed statistic result
limitations
```

The analyser does not recompute statistics. It writes a cautious report that:

```text
does not say proved
mentions small sample size
does not overclaim significance
distinguishes exploratory result from proof
explains direction of condition comparisons carefully
```

## Streamlit UI

The app package is `labrat_streamlit`.

It is a single-page chat-first app with no sidebar in v1.

Layout:

```text
labrat-sk

Status row:
Domain: ready
Script: none / generated / check failed / checked
Execution: not run / running / completed / failed
Statistics: not calculated / calculated
Report: not generated / generated

Domain setup:
Hardwired toy_math_domain active
Future: manifest upload and external domain loading

Planner chat history

Action buttons:
[Generate script] [Execute] [Calculate statistics] [Generate report]

Chat input:
Ask the Planner a question, enter a hypothesis, or give an instruction...
```

Buttons are shortcuts into backend workflow commands. They are not independent
business logic. If an action cannot proceed, the app writes a chat message
explaining what is missing.

`Generate script` is Planner-mediated: it asks the graph to let the Planner
complete any missing prerequisite tools, generate a script, and check it.
`Execute` is user-owned: it submits an explicit execution request to the graph.
The Planner may not trigger actual checked-script execution as a tool.

Rendering:

```text
text -> st.markdown
manifest/proposal/checker/execution/statistics -> st.json or markdown summary
script -> st.code(language="python")
report -> st.markdown
errors -> st.error
```

Streamlit state stores the active `LabratSessionState`, but state transitions
are owned by `labrat_sk.workflow`. The UI must not duplicate planner, checker,
runner, statistics, or analyser logic.

## Streamlit Blocking Operations

The v1 Streamlit app may block while LangGraph, LLM calls, probes, checked-script
execution, statistics, or report generation run. Every blocking workflow action
must go through one unified Streamlit wrapper so the user always sees live
processing feedback.

No chat input or button handler should call `labrat_sk.workflow` directly.
Handlers call a local helper such as:

```python
def run_workflow_action(label: str, action: Callable[[], LabratSessionState]) -> None:
    append_ui_event("started", label)
    with st.spinner(label):
        try:
            st.session_state.labrat_state = action()
        except Exception as exc:
            append_ui_event("error", f"{label} failed", str(exc))
            return
    append_ui_event("completed", label)
```

Required labels:

```text
chat input -> Thinking...
Generate script -> Generating and checking script...
Execute -> Executing checked script...
Calculate statistics -> Calculating statistics...
Generate report -> Generating report...
```

The live spinner is the immediate indication during the blocking call. After
the graph reaches `END_TURN`, the durable chat timeline shows the detailed
`LabratToolEvent` history.

Checked-script execution must use the same wrapper. During execution the user
should see:

```text
Status row:
Execution: running

Chat:
started: Executing checked script...

Spinner:
Executing checked script...
```

After successful execution:

```text
completed: Executing checked script.
Collected 6 trial results across 2 condition groups.
```

After failed execution with Planner feedback:

```text
error: Execution failed.
The script did not produce a valid observations dictionary.

started: Returning execution feedback to Planner...
completed: Revised script checked. Press Execute again to run it.
```

The UI should not try to stream every intermediate event during the blocking
call in v1. The spinner is live feedback; the chat timeline is the post-run
audit trail.

## Tool Call Visualization

Every Planner tool call and every user-command graph node is visible in the
Streamlit chat.

Example:

```text
started: Reading domain manifest...
completed: Domain manifest loaded.

started: Running probe for condition plain...
completed: Probe returned MathModelResult(...)

started: Testing evaluator evaluate_exact_answer...
completed: Evaluator returned True.

started: Checking generated script...
error: Checker rejected script: import statements are not allowed.
```

Visible tool events should cover:

```text
read_domain
resolve_hypothesis
select_variables
define_conditions
run_probe
test_evaluator
generate_script
check_script
append_checker_feedback_to_planner_context
append_execution_feedback_to_planner_context
execute_checked_script
calculate_statistics
generate_report
```

These are user-facing workflow events, not raw LLM traces. `run_probe` is a
Planner tool. `execute_checked_script` is a user-command graph node and must
not be exposed as a Planner LLM tool.

## Error Handling

Common failures:

```text
Labrat settings missing or invalid
LLM provider unavailable
hypothesis does not map to domain
Planner returns no script
Planner script fails checker
Planner cannot produce a checked script within retry limit
script execution raises
script does not produce valid trial_results or observations
evaluator output cannot adapt to scalar
statistic function incompatible with observation values
analyser LLM unavailable
```

Behavior:

- Keep previous valid state unless a backend call returns a valid replacement.
- Execution is blocked unless checker passes.
- Statistics are blocked unless valid observations exist.
- Report is blocked unless statistics exist.
- Probe failures are shown as probe errors and do not affect final evidence.
- Failed script generation/checking loops back into the Planner up to the retry
  limit.
- Failed execution or invalid execution output loops back into the Planner up to
  the retry limit, then statistics remain blocked if execution still fails.

## Testing

Add focused tests for non-Streamlit logic first.

Backend tests:

```text
toy_math_domain Labrat interface
Labrat settings parsing
LangSmith settings and no-op tracing behavior
RawManifest extraction from registries
deterministic toy AnnotationOverlay merge
DomainRuntime loader
LangGraph router and gate behavior
LangSmith RunnableConfig run names, tags, and metadata
LangSmith payload sanitization settings
hypothesis resolution state behavior with fake Planner output
probe construction and evaluator calls with fake registries
evaluator scalar adaptation
statistics functions
script checker allowed AST cases
script checker rejected AST cases
restricted script runner success
restricted script runner failure
workflow state transitions
Planner checker/execution feedback loop with fake chat model
analyser with fake chat model
```

Streamlit-adjacent tests:

```text
state initialization
status mapping
chat message rendering helpers
tool event rendering helpers
blocking workflow wrapper labels and event creation
button command routing helpers where pure
```

Manual verification:

```powershell
streamlit run labrat_streamlit/app.py
```

Check:

- the app starts with `toy_math_domain` active;
- domain status is ready;
- chat can resolve a valid toy-domain hypothesis;
- unsupported hypotheses produce questions or alternatives;
- probe calls are visible in chat;
- evaluator test calls are visible in chat;
- script generation shows generated code;
- checker failures return structured feedback to the Planner;
- execution failures return structured feedback to the Planner;
- every chat/button workflow action shows a spinner while blocked;
- Execute specifically shows `Executing checked script...` while blocked;
- execution success/failure appears in the durable chat timeline after rerender;
- execution is blocked when the final checker result fails;
- checked scripts can execute;
- repeated execution overwrites active results;
- statistics are calculated from active observations;
- analyser report appears after statistics exist.

Run the normal repository verification:

```powershell
ruff format .
pytest -q
ruff check .
pyright
```

## Implementation Order

1. Add Labrat interface registries to `toy_math_domain`.
2. Add `labrat_sk.models`.
3. Add Labrat settings parsing.
4. Add `labrat_sk.tracing` for optional LangSmith config, run naming, tags,
   metadata, no-op behavior, and payload sanitization.
5. Add raw manifest extraction and deterministic toy overlay merge.
6. Add `DomainRuntime` and the hardwired toy loader.
7. Add initial `labrat_sk.graph` state, routers, gates, and event plumbing.
8. Add statistic functions and evaluator scalar adaptation.
9. Add probe helpers.
10. Add AST script checker.
11. Add restricted script runner.
12. Add Planner LLM wrapper and workflow state transitions with fake-model
    tests.
13. Add script generation/check/execution feedback retry workflow.
14. Add analyser LLM wrapper.
15. Add `labrat_streamlit` state and components.
16. Add `labrat_streamlit/app.py`.
17. Run full verification and manual Streamlit smoke test.

## Open Future Work

- Upload prepared `DomainManifest` JSON for viewing/planning.
- Load a local Python domain module that exposes `LABRAT_MODELS`,
  `LABRAT_FUNCTIONS`, and a domain description.
- Add LLM-based `AnnotationOverlay` generation.
- Add external backend execution through subprocess or CLI protocol.
- Add persistence and run history.
- Add result reuse.
- Add advanced statistical functions.
- Add Character Lab domain evaluators.
