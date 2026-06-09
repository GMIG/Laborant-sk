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
with an LLM, checks and repairs that code through the same Planner LLM loop,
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
    "script_repair_retries": 2,
    "max_probe_calls": 4,
    "max_script_loop_depth": 3,
    "max_loop_iterations": 20
  }
}
```

There is no separate reviewer role in v1. Script repair uses the Planner LLM
settings and prompt path.

The deterministic toy annotation overlay means v1 does not need an annotation
LLM role. LLM-based annotation is future work.

## Planner Workflow

The Planner is not a general chatbot. It operates through the labrat workflow
and must complete a required procedure before script generation can be accepted.

Procedure:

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
11. Check and automatically repair through the same Planner LLM loop if needed.

If the user asks for script generation before required steps are complete, the
backend should drive the Planner through the missing steps instead of allowing
an immediate script.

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
checker issues when repairing
failed script when repairing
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

## Script Check And Repair Loop

When a script is generated:

1. Store and show the script.
2. Run the deterministic checker immediately.
3. If the checker passes, mark the script checked.
4. If the checker fails, automatically re-prompt the same Planner LLM.
5. Include the failed script, checker issues, workflow state, and previous
   conversation in the repair prompt.
6. Check the repaired script.
7. Repeat until the script passes or `script_repair_retries` is exhausted.
8. Block execution if the final checker result still fails.

Planner returns no script is treated as a repairable generation failure. The
Planner is automatically prompted again with the failure reason and current
workflow state.

There is no separate `reviewer.py` role in v1.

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
the Planner can repair using precise feedback.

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
execution result and the workflow does not proceed to statistics.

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

## Tool Call Visualization

Every backend tool call is visible in the Streamlit chat.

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
repair_script
execute_script
calculate_statistics
generate_report
```

These are user-facing workflow events, not raw LLM traces.

## Error Handling

Common failures:

```text
Labrat settings missing or invalid
LLM provider unavailable
hypothesis does not map to domain
Planner returns no script
Planner script fails checker
Planner cannot repair within retry limit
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

## Testing

Add focused tests for non-Streamlit logic first.

Backend tests:

```text
toy_math_domain Labrat interface
Labrat settings parsing
RawManifest extraction from registries
deterministic toy AnnotationOverlay merge
DomainRuntime loader
hypothesis resolution state behavior with fake Planner output
probe construction and evaluator calls with fake registries
evaluator scalar adaptation
statistics functions
script checker allowed AST cases
script checker rejected AST cases
restricted script runner success
restricted script runner failure
workflow state transitions
Planner repair retry loop with fake chat model
analyser with fake chat model
```

Streamlit-adjacent tests:

```text
state initialization
status mapping
chat message rendering helpers
tool event rendering helpers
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
- checker failures trigger automatic Planner repair;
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
4. Add raw manifest extraction and deterministic toy overlay merge.
5. Add `DomainRuntime` and the hardwired toy loader.
6. Add statistic functions and evaluator scalar adaptation.
7. Add probe helpers.
8. Add AST script checker.
9. Add restricted script runner.
10. Add Planner LLM wrapper and workflow state transitions with fake-model
    tests.
11. Add script generation/check/repair retry workflow.
12. Add analyser LLM wrapper.
13. Add `labrat_streamlit` state and components.
14. Add `labrat_streamlit/app.py`.
15. Run full verification and manual Streamlit smoke test.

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
