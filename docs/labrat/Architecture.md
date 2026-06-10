# labrat-sk architectural report

## 1. Overall architecture and boundaries

### 1.1 Project definition

**labrat-sk** is a minimal LangGraph-based agentic workflow for testing a typed stochastic domain through an interactive Planner agent.

The current demo domain is a tiny arithmetic domain around an Ollama `llama3.2:3b` model. The domain asks the model to solve simple arithmetic tasks and then measures the result with small evaluator functions.

The larger motivation is Character Lab, but Character Lab integration is out of scope for this distilled implementation.

### 1.2 Core thesis

The core of **labrat-sk** is the **Planner chat**.

The Planner chat is the actual interaction surface of the experiment designer. It is not a one-shot hypothesis form and not a general chatbot. It is a constrained interactive agent with three modes:

```text
Hypothesis design mode
Probe mode
Script mode
```

The Planner reads an annotated domain interface, receives or refines one user hypothesis, probes approved domain functions when needed, designs an experiment, generates executable Python code, checks and repairs that code, waits for explicit user execution approval, runs the script in a restricted namespace, processes observations deterministically, and sends statistics to an analyser LLM.

### 1.3 Phase separation

The system has two large phases.

First, it prepares the domain. This happens before the user enters a hypothesis.

```text
Domain package
↓
Explicit model registry
↓
Explicit function registry
↓
RawManifest
↓
LLM AnnotationOverlay
↓
DomainManifest
```

Second, the Planner chat designs and runs one experiment.

```text
Planner chat starts
↓
User works in Hypothesis design / Probe / Script mode
↓
Planner produces or updates one experiment proposal
↓
Planner generates script when requested
↓
Hardcoded checker validates script
↓
Architectural Reviewer repairs if needed
↓
Checker validates repaired script
↓
User explicitly initiates execution
↓
Restricted script runner executes
↓
Observation processor computes selected statistic
↓
Analyser LLM writes report
```

### 1.4 Boundaries

In scope:

```text
toy math domain
explicit model registry
explicit function registry
RawManifest generation
LLM annotation
DomainManifest generation
Planner chat with three modes
Planner probe calls
generated Python script
hardcoded script checker
Architectural Reviewer repair
CLI approval and execution command
restricted in-process script execution
scalar observations
Planner-selected statistic function
deterministic observation processing
analyser LLM report
```

Out of scope:

```text
persistence
UI
Character Lab execution
CLI backend for external apps
result reuse
advanced statistical framework
production-grade sandboxing
multiple simultaneous hypotheses
general domain Q&A mode
```

### 1.5 One hypothesis per session

The minimal version supports one hypothesis per Planner session.

The Planner may discuss alternative experiment directions during Hypothesis design mode, but the active workflow locks to one hypothesis, one experiment proposal, one generated script, one execution, one selected statistic function, one statistics result, and one report.

### 1.6 No persistence in this version

All state is in memory.

No database, no artifact storage, no result reuse. This is deliberate. The goal is to prove the core agentic workflow first.

---

## 2. Terminology

### 2.1 Software architecture terms

**Domain package**: The Python domain containing typed Pydantic models and registered functions.

**Runtime Model Registry**: An in-memory mapping from stable model IDs to actual Pydantic model classes.

**Runtime Function Registry**: An in-memory mapping from stable function IDs to actual Python callables.

**Statistic Function Registry**: An in-memory mapping from stable statistic function IDs to approved deterministic statistic functions.

**Model ID**: A stable string identifier for an approved Pydantic model.

**Function ID**: A stable string identifier for an approved callable.

**Statistic function ID**: A stable string identifier for an approved statistic function.

**RawManifest**: Automatically extracted model schemas and function signatures.

**AnnotationOverlay**: A semantic patch that labels discovered models, fields, and functions with experimental roles.

**DomainManifest**: The compact, annotated domain description consumed by the Planner.

**General domain description**: Short natural-language description of the domain supplied to the Planner alongside schemas and annotations.

**Planner chat**: The interactive LangGraph agent interface where the user designs, probes, and prepares the experiment.

**Generated script**: Python code produced by the Planner to run the experiment.

**Hardcoded checker**: Deterministic AST and compatibility checker over generated Python.

**Architectural Reviewer**: A second LLM pass that critiques and repairs the generated script after checker feedback.

**Restricted namespace**: The limited set of approved classes and functions available to the generated script during `exec`.

**HITL**: Human-in-the-loop approval and execution request.

### 2.2 Experimental and statistical terms

**Hypothesis**: The user’s claim to test.

**Experiment parameter**: The selected field or setting varied by the experiment.

**Independent variable**: The experiment parameter selected for active variation.

**Independent variable candidate**: A field that may be selected as the independent variable.

**Control variable candidate**: A field that may be fixed across conditions.

**Condition**: One tested value of the selected independent variable.

**Trial**: One execution of the selected runner under one condition.

**Replicate**: A repeated trial under the same condition.

**Trial result**: The raw output returned by the domain runner.

**Evaluator**: A domain function that turns a trial result into a scalar observation.

**Observation method**: The selected evaluator function.

**Observation**: A scalar value returned by the observation method.

**Statistic function**: A deterministic function selected by the Planner to process observations.

**Statistic result**: Condition-level processed result produced by the statistic function.

**Analyser LLM**: The LLM that receives statistics and writes the final report.

### 2.3 Term mapping to toy math domain

| General term                   | Toy math domain mapping                                                                                                                       |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Domain package                 | toy arithmetic domain using Ollama                                                                                                            |
| Model                          | `ArithmeticOperation`, `ProblemPresentation`, `MathModelResult`                                                                               |
| Runner                         | `run_math_model`                                                                                                                              |
| Evaluator / observation method | `evaluate_exact_answer`, `evaluate_format_compliance`                                                                                         |
| Independent variable candidate | `ArithmeticOperation.operation`, `ProblemPresentation.wording`, `ProblemPresentation.answer_format`, `ProblemPresentation.include_distractor` |
| Condition                      | one tested value, for example `plain`, `word_problem`, `integer_only`, `json`, `add`, `multiply`                                              |
| Trial                          | one call to `run_math_model`                                                                                                                  |
| Trial result                   | `MathModelResult`                                                                                                                             |
| Observation                    | scalar output from evaluator, for example `True`, `False`, `85`, `0.91`                                                                       |
| Statistic function             | `boolean_rate_by_condition`, `numeric_mean_by_condition`, `numeric_summary_by_condition`                                                      |
| Statistic result               | per-condition rate, mean, standard deviation, min, max                                                                                        |
| Report                         | analyser LLM explanation of computed statistics                                                                                               |

---

## 3. Domain ingestion and annotation

### 3.1 Purpose

This part prepares the domain before the user enters a hypothesis.

It turns explicit Python registries, raw schemas, function signatures, and a general domain description into a Planner-readable `DomainManifest`.

### 3.2 Inputs

The domain exposes two explicit registries.

Model registry:

```text
LABRAT_MODELS = {
  "ArithmeticOperation": ArithmeticOperation,
  "ProblemPresentation": ProblemPresentation,
  "MathModelResult": MathModelResult
}
```

Function registry:

```text
LABRAT_FUNCTIONS = {
  "run_math_model": run_math_model,
  "evaluate_exact_answer": evaluate_exact_answer,
  "evaluate_format_compliance": evaluate_format_compliance
}
```

The domain also supplies a short general domain description.

Example:

```text
This domain tests a local Ollama language model on small arithmetic tasks. ArithmeticOperation describes the arithmetic task. ProblemPresentation describes how the task is presented. run_math_model sends the prompt to the model. Evaluators return scalar measurements of the model result.
```

The system does not scan the whole repository.

### 3.3 Runtime Model Registry

Purpose: preserve executable links to original Pydantic model classes.

Shape:

```text
model_id -> actual Pydantic model class
```

Example:

```text
"ArithmeticOperation" -> ArithmeticOperation
"ProblemPresentation" -> ProblemPresentation
"MathModelResult" -> MathModelResult
```

The Planner does not receive these classes directly. It sees only model IDs, schemas, descriptions, and annotations.

### 3.4 Runtime Function Registry

Purpose: preserve executable links to original Python functions.

Shape:

```text
function_id -> actual Python callable
```

Example:

```text
"run_math_model" -> run_math_model
"evaluate_exact_answer" -> evaluate_exact_answer
"evaluate_format_compliance" -> evaluate_format_compliance
```

The Planner does not receive unrestricted callables. It receives function IDs, signatures, docstrings, and annotations.

### 3.5 RawManifest

`RawManifest` is generated automatically from explicit registries.

It contains technical facts only:

```text
model IDs
model JSON schemas
function IDs
function signatures
parameter types
return types
docstrings
general domain description
```

Important boundary:

```text
RawManifest does not store actual Python model classes.
RawManifest does not store actual Python callables.
RawManifest does not contain experimental meaning.
```

### 3.6 Possible function annotations

The annotation step may label functions with these roles:

| Function annotation | Meaning                                                                 |
| ------------------- | ----------------------------------------------------------------------- |
| `trial_runner`      | Function performs one domain trial and returns a trial result.          |
| `evaluator`         | Function converts a trial result into a scalar observation.             |
| `helper`            | Function is useful for domain work but not a trial runner or evaluator. |
| `runtime_excluded`  | Function must not be exposed to the Planner or generated script.        |
| `unknown`           | LLM cannot confidently classify the function.                           |

For the toy domain:

```text
run_math_model = trial_runner
evaluate_exact_answer = evaluator
evaluate_format_compliance = evaluator
```

### 3.7 Possible model field annotations

The annotation step may label model fields with these roles:

| Field annotation                 | Meaning                                                       |
| -------------------------------- | ------------------------------------------------------------- |
| `independent_variable_candidate` | Field may be selected as the independent variable.            |
| `control_variable_candidate`     | Field may be held fixed across conditions.                    |
| `artifact_source`                | Field contains raw output useful for inspection or reporting. |
| `runtime_metadata`               | Field is metadata rather than an experimental variable.       |
| `not_experimental`               | Field should normally not be used in experiment design.       |
| `unknown`                        | LLM cannot confidently classify the field.                    |

For the toy domain:

```text
ArithmeticOperation.operation = independent_variable_candidate
ArithmeticOperation.a = control_variable_candidate
ArithmeticOperation.b = control_variable_candidate
ProblemPresentation.wording = independent_variable_candidate
ProblemPresentation.answer_format = independent_variable_candidate
ProblemPresentation.include_distractor = independent_variable_candidate
MathModelResult.raw_output = artifact_source
```

### 3.8 AnnotationOverlay

`AnnotationOverlay` is produced by an LLM annotation step.

It receives the `RawManifest` and returns semantic labels.

It does not create code.

It does not rewrite `RawManifest`.

It contains:

```text
function_annotations
field_annotations
model_annotations
notes
warnings
```

### 3.9 DomainManifest

`DomainManifest` is created by merging:

```text
RawManifest + AnnotationOverlay
```

It is the main domain knowledge object given to the Planner.

It contains:

```text
general domain description
registered model IDs
model JSON schemas
registered function IDs
function signatures
annotated function roles
annotated field roles
available trial runners
available evaluators
candidate independent variables
candidate control variables
artifact sources
warnings
```

### 3.10 Domain ingestion output

Domain ingestion produces the materials needed for experiment design and controlled execution.

```text
DomainManifest
Runtime Model Registry
Runtime Function Registry
```

`DomainManifest` is used for planning.

The runtime registries are used for controlled construction and execution.

---

## 4. Experiment designer

### 4.1 Purpose

The Experiment Designer is the central Planner chat.

It is an interactive LangGraph agent experience with exactly three user-facing modes:

```text
Hypothesis design mode
Probe mode
Script mode
```

It is not a general domain Q&A chatbot. Any explanation should support one of the three modes.

### 4.2 LangGraph role

LangGraph manages the Planner state and routes between tool calls.

The Planner node keeps the conversation alive. Tool nodes execute controlled actions. State stores previous tool call results, so the Planner can use earlier probes, checker errors, generated scripts, and repair attempts.

Minimal Planner graph shape:

```text
planner_chat
↓
mode_router
↓
tool_call_router
↓
selected_tool_node
↓
store_tool_result_in_state
↓
planner_chat
```

The full graph wraps this chat loop inside the larger workflow:

```text
scan_domain
↓
annotate_domain_with_llm
↓
build_domain_manifest
↓
planner_chat
↓
planner_tool_loop
↓
user_execution_request
↓
execute_script
↓
process_observations
↓
analyse_statistics
```

### 4.3 Planner chat modes

#### 4.3.1 Hypothesis design mode

Purpose: turn the user’s hypothesis or rough idea into an experiment proposal.

User examples:

```text
I want to test whether word_problem makes the model less accurate.
Maybe answer_format matters more?
Compare plain and word_problem.
Use exact answer correctness.
```

Planner updates:

```text
hypothesis
selected independent variable
conditions
selected runner or runners
selected observation method
selected statistic function
sample size
planner_proposal
```

#### 4.3.2 Probe mode

Purpose: run tiny controlled domain calls before generating the final script.

User examples:

```text
Run one plain example.
Try one word_problem example.
Check what evaluate_exact_answer returns.
Probe json format once.
```

Planner tools used:

```text
construct_model
call_domain_function
call_evaluator
record_probe_result
```

Probe results are stored in state.

Probe results are not final experiment evidence.

#### 4.3.3 Script mode

Purpose: generate, show, check, repair, and execute the experiment script.

User examples:

```text
Generate script.
Show script.
Check script.
Repair script.
Execute.
Cancel.
```

Planner tools used:

```text
generate_script
check_script
review_and_repair_script
```

Execution is only possible from Script mode and only after checker success.

### 4.4 Planner responsibilities

The Planner can:

```text
read DomainManifest
receive and refine one user hypothesis
identify candidate independent variables
select conditions as tested values of the independent variable
select one or more trial runners if justified
select an observation method
select a statistic function
run small probe calls
inspect probe results
generate executable Python code
show the generated script to the user
run the checker tool
revise after checker feedback
call Architectural Reviewer for repair
```

The Planner cannot:

```text
bypass the checker
execute unchecked code
write files
write DB records
access arbitrary Python objects
approve execution by itself
```

### 4.5 Planner tools

The Planner has these tools. Each tool can be invoked by the user through chat or by the Planner when needed.

| Tool                                        | Mode              | When it is called                                                                     | Result stored in state                       |
| ------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------- | -------------------------------------------- |
| `get_domain_manifest()`                     | Hypothesis design | When the Planner needs available models, functions, roles, or candidate variables.    | latest domain manifest view                  |
| `construct_model(model_id, kwargs)`         | Probe             | During probes, when the Planner wants to create a concrete domain object.             | constructed object or validation error       |
| `call_domain_function(function_id, kwargs)` | Probe             | During probes, when the Planner wants to test a runner or helper on a small input.    | probe trial result or error                  |
| `call_evaluator(function_id, kwargs)`       | Probe             | During probes, when the Planner wants to inspect an evaluator output.                 | scalar observation or error                  |
| `record_probe_result(...)`                  | Probe             | After a probe, to preserve useful evidence in Planner state.                          | probe history                                |
| `generate_script(...)`                      | Script            | When the user or Planner asks to create executable experiment code.                   | generated script and script summary          |
| `check_script(script_ref)`                  | Script            | When the user or Planner asks whether the script is valid and safe enough to execute. | checker result                               |
| `review_and_repair_script(...)`             | Script            | When checker errors or semantic concerns need LLM repair.                             | reviewer result and optional repaired script |

### 4.6 State keeps previous tool results

Planner state should keep earlier tool call results.

Minimal Planner state fields:

```text
planner_messages
current_planner_mode
planner_probe_results
planner_proposal
generated_script
script_summary
checker_result
reviewer_result
repaired_script
repaired_checker_result
```

This is important because the Planner may need to use earlier probe outputs when generating or repairing the script.

### 4.7 PlannerProposal

The Planner produces a proposal before or together with script generation.

Minimal proposal:

```text
hypothesis interpretation
selected independent variable
conditions
selected runner or runners
selected observation method
selected statistic function
sample size
rationale
probe evidence
```

Example:

```text
hypothesis:
  word-problem presentation makes the model less accurate

selected independent variable:
  ProblemPresentation.wording

conditions:
  plain
  word_problem

selected runner:
  run_math_model

selected observation method:
  evaluate_exact_answer

selected statistic function:
  boolean_rate_by_condition

sample size:
  3 trials per condition
```

### 4.8 Observation method selection

The Planner selects the evaluator that produces the scalar observations.

For the toy domain:

```text
evaluate_exact_answer -> bool
evaluate_format_compliance -> bool
```

The evaluator output is appended into `observations[condition]`.

### 4.9 Statistic function selection

The Planner selects a statistic function from approved presets.

Minimal approved statistic functions:

```text
boolean_rate_by_condition
numeric_mean_by_condition
numeric_summary_by_condition
```

The selected statistic function must be compatible with the selected observation method.

Examples:

```text
evaluate_exact_answer -> bool -> boolean_rate_by_condition
evaluate_format_compliance -> bool -> boolean_rate_by_condition
future numeric evaluator -> int/float -> numeric_summary_by_condition
```

The Planner chooses the statistic function.

Python executes it deterministically after the script finishes.

### 4.10 Script generation as a tool

Script generation is a Planner tool.

The user can ask:

```text
generate script
show script
check script
repair script
execute
cancel
```

`generate_script(...)` creates a Python script and stores it in state as `generated_script`.

Script generation does not automatically execute anything.

### 4.11 Hardcoded checker as a tool

The checker is a deterministic tool.

The Planner can call:

```text
check_script(generated_script)
```

The checker returns structured errors if the script fails.

Checker errors return to Planner state and can be used for repair.

### 4.12 Architectural Reviewer

After the hardcoded checker, a second LLM can review and repair the script.

The reviewer receives:

```text
user hypothesis
DomainManifest
PlannerProposal
generated script
checker result
```

The reviewer returns:

```text
approved
needs_repair
rejected
repaired_script
issues
user_explanation
```

Important rule:

```text
Repaired code must pass the hardcoded checker again.
Reviewer cannot override checker failure.
```

### 4.13 Experiment designer output

The Experiment Designer produces enough information to run the experiment.

```text
PlannerProposal
generated_script
checker_result
optional repaired_script
repaired_checker_result
```

The user must explicitly request execution.

---

## 5. Script runner

### 5.1 Purpose

The Script Runner executes the checked and user-approved generated Python script.

It uses in-process `exec` with a restricted namespace.

### 5.2 Execution architecture

Chosen option:

```text
direct in-process exec with restricted namespace
```

Flow:

```text
user requests execution
↓
runtime prepares restricted namespace
↓
runtime execs generated script
↓
script fills trial_results and observations
↓
runtime reads those variables from namespace
↓
runtime catches execution errors
↓
runtime returns ExecutionResult
```

### 5.3 Restricted namespace

Allowed direct names are taken from the approved model and function registries.

For the toy domain:

```text
ArithmeticOperation
ProblemPresentation
run_math_model
evaluate_exact_answer
evaluate_format_compliance
```

Forbidden:

```text
imports
open
eval
exec
subprocess
os
sys
requests
network calls from generated script
raw file access
raw DB access
unknown names
unknown functions
unknown classes
unbounded loops
global mutation
dunder access
arbitrary attribute access
```

Note: `run_math_model` may call Ollama internally because it is an approved domain function. The generated script must not perform network calls directly.

### 5.4 Direct approved calls

Generated scripts use normal readable Python.

Example shape:

```text
operation = ArithmeticOperation(...)
presentation = ProblemPresentation(...)
result = run_math_model(operation, presentation)
obs = evaluate_exact_answer(result)
```

This is a deliberate simplification.

The safety boundary is:

```text
hardcoded checker
+
restricted namespace
+
strict output convention
```

### 5.5 Observation and statistic functions

The generated script runs the selected observation method.

Example:

```text
obs = evaluate_exact_answer(result)
observations[wording].append(obs)
```

The generated script does not run the statistic function.

The system runs the Planner-selected statistic function after script execution.

Example:

```text
statistic_result = boolean_rate_by_condition(observations)
```

So the split is:

```text
generated script:
  runner calls
  observation method calls
  fill trial_results
  fill observations

observation processor:
  selected statistic function
  process observations
  produce statistic result
```

### 5.6 Result collection convention

Top-level `exec(...)` does not return values.

Therefore, generated scripts must fill exactly these variables:

```text
trial_results = []
observations = {}
```

`trial_results` is a list of raw domain results.

`observations` is a dictionary:

```text
dict[str, list[bool | int | float]]
```

The key is the condition ID. The condition ID is the tested value of the selected independent variable.

The value is the list of scalar observations for that condition.

Example:

```text
observations = {
  "plain": [True, True, False],
  "word_problem": [True, False, False]
}
```

### 5.7 Correct generated script shape

Minimal expected script pattern:

```text
trial_results = []
observations = {
    "plain": [],
    "word_problem": [],
}

for wording in ["plain", "word_problem"]:
    for replicate_index in range(3):
        operation = ArithmeticOperation(
            a=17,
            b=5,
            operation="multiply",
        )

        presentation = ProblemPresentation(
            wording=wording,
            answer_format="integer_only",
            include_distractor=False,
        )

        result = run_math_model(operation, presentation)
        trial_results.append(result)

        obs = evaluate_exact_answer(result)
        observations[wording].append(obs)
```

The generated script does not compute statistics.

It only collects raw trial results and scalar observations by condition.

### 5.8 Script checker requirements

The checker should verify:

```text
script fills trial_results
script fills observations
observations is a condition-keyed dictionary
script appends raw results to trial_results
script appends scalar evaluator output to observations[condition]
script calls at least one approved evaluator
script creates at least two conditions
script uses bounded loops only
script does not call unknown functions
script does not construct unknown models
script does not compute final report
```

The checker should reject clearly unsafe code.

The checker should avoid overfitting to one exact script shape.

### 5.9 Error handling

The Script Runner must catch execution errors.

Possible errors:

```text
model construction error
domain function error
Ollama unavailable
evaluator error
missing trial_results
missing observations
wrong observation shape
non-scalar observation value
unexpected exception during exec
```

The runner returns:

```text
ExecutionResult
  trial_results
  observations
  errors
  logs
```

If execution fails, the graph should not continue to statistics unless a valid `observations` object exists.

### 5.10 Script runner output

The Script Runner returns the data needed for deterministic observation processing.

```text
trial_results
observations
execution_errors
execution_logs
```

---

## 6. Observation processor, statistics, and analyser LLM

### 6.1 Purpose

This part processes scalar observations, computes deterministic statistics with the Planner-selected statistic function, and sends the result to the analyser LLM.

### 6.2 Observation structure

The generated script stores observations like this:

```text
observations: dict[str, list[bool | int | float]]
```

Example:

```text
{
  "plain": [True, True, False],
  "word_problem": [True, False, False]
}
```

This structure is intentionally simple.

The condition grouping is encoded by the dictionary keys.

### 6.3 Statistic function registry

Statistic functions should be registered in a small approved registry.

Example:

```text
STATISTIC_FUNCTIONS = {
  "boolean_rate_by_condition": boolean_rate_by_condition,
  "numeric_mean_by_condition": numeric_mean_by_condition,
  "numeric_summary_by_condition": numeric_summary_by_condition
}
```

The Planner sees statistic IDs, descriptions, accepted value types, and output shapes.

### 6.4 Statistic function selection

The Planner selects a statistic function during experiment design.

The selected statistic function must be compatible with the selected observation method.

Examples:

```text
bool observation -> boolean_rate_by_condition
int/float observation -> numeric_mean_by_condition
int/float observation -> numeric_summary_by_condition
```

### 6.5 Why “by condition”

A condition is one tested value of the selected independent variable.

So `numeric_mean_by_condition` means:

```text
compute a numeric mean separately for each tested value of the independent variable
```

Example:

```text
selected independent variable:
  ProblemPresentation.wording

conditions:
  plain
  word_problem
```

Then:

```text
numeric_mean_by_condition
```

means:

```text
mean for plain
mean for word_problem
```

### 6.6 Boolean statistics

For boolean observations, use:

```text
boolean_rate_by_condition
```

Input:

```text
{
  "plain": [True, True, False],
  "word_problem": [True, False, False]
}
```

Output:

```text
plain:
  count = 3
  success_count = 2
  rate = 0.67

word_problem:
  count = 3
  success_count = 1
  rate = 0.33
```

### 6.7 Numeric statistics

For integer or float observations, use one of:

```text
numeric_mean_by_condition
numeric_summary_by_condition
```

`numeric_mean_by_condition` returns:

```text
count
mean
```

`numeric_summary_by_condition` returns:

```text
count
mean
standard deviation
min
max
```

Standard deviation is only required for numeric values.

### 6.8 Condition comparison

For two conditions, statistic functions may also compute a simple difference.

Example:

```text
difference = statistic(condition_b) - statistic(condition_a)
```

The report must explain direction carefully.

### 6.9 Analyser LLM input

The analyser LLM receives:

```text
hypothesis
PlannerProposal
selected independent variable
conditions
selected runner
selected observation method
selected statistic function
observations
statistic result
limitations
```

It does not recompute statistics.

It explains computed statistics.

### 6.10 Analyser LLM output

The analyser LLM writes a short report:

```text
what was tested
which independent variable was varied
which conditions were compared
which observation method was used
which statistic function was applied
what the observed result was
whether the result supports or does not support the hypothesis
limitations
```

Required style:

```text
do not say proved
mention low sample size
do not overclaim statistical significance
distinguish exploratory result from proof
```

### 6.11 Observation processing output

Observation processing and analysis produce:

```text
StatisticResult
Report
```

---

## 7. Minimal LangGraph structure

### 7.1 Top-level graph

```text
START
↓
scan_domain
↓
annotate_domain_with_llm
↓
build_domain_manifest
↓
planner_chat
↓
planner_tool_loop
↓
cli_user_execution_request
↓
execute_script
↓
process_observations
↓
analyse_statistics
↓
END
```

### 7.2 Planner chat modes in graph state

The Planner chat can be in one of three modes:

```text
hypothesis_design
probe
script
```

The mode may be inferred from the user message or stored explicitly in state.

### 7.3 Principal State object

Minimal state:

```text
runtime_model_registry
runtime_function_registry
statistic_function_registry

raw_manifest
annotation_overlay
domain_manifest

hypothesis
current_planner_mode

planner_messages
planner_probe_results
planner_proposal

generated_script
generated_script_visible_to_user
script_summary
checker_result

reviewer_result
repaired_script
repaired_checker_result

execution_requested_by_user
approved

trial_results
observations
statistic_result
report

status
errors
```

### 7.4 Important state rules

```text
hypothesis is empty during domain ingestion
hypothesis is filled only in Planner chat
Planner mode is one of hypothesis_design, probe, script
tool call results are kept in state
generated_script is stored in state after generate_script tool
checker_result is stored after check_script tool
execution starts only after user execution request
trial_results and observations are filled only by script execution
statistic_result is computed after execution
report is generated after statistic_result
```

---

## 8. Normal single workflow

### Step 1: Load domain package

System loads explicit model and function registries.

No user hypothesis exists yet.

### Step 2: Scan domain

System generates `RawManifest`.

### Step 3: Annotate domain

LLM receives `RawManifest` and returns `AnnotationOverlay`.

### Step 4: Build DomainManifest

System merges:

```text
RawManifest + AnnotationOverlay = DomainManifest
```

### Step 5: Start Planner chat

The user enters the actual experiment designer chat.

The chat has three modes:

```text
Hypothesis design
Probe
Script
```

### Step 6: Hypothesis design mode

The user gives or refines one hypothesis.

Planner selects:

```text
independent variable
conditions
runner or runners
observation method
statistic function
sample size
```

### Step 7: Probe mode

Planner may construct objects and call approved functions/evaluators.

These are probes only.

### Step 8: Script mode

Planner generates, shows, checks, repairs, and prepares the script for execution.

### Step 9: User initiates execution

CLI shows:

```text
proposal
script
checker result
reviewer result
```

Execution starts only after user command:

```text
execute
```

If checker failed, execution is blocked.

### Step 10: Script runner executes

Runtime executes the script in restricted namespace.

Script fills:

```text
trial_results
observations
```

### Step 11: Observation processor computes statistics

The Planner-selected statistic function processes:

```text
observations: dict[str, list[bool | int | float]]
```

### Step 12: Analyser LLM writes report

Analyser LLM receives computed statistics and writes a cautious report.

---

## 9. Future full-version tools

These tools are not part of the distilled MVP, but the architecture should leave room for them.

### 9.1 Sampling tools

```text
simple_sampler(...)
balanced_sampler(...)
paired_sampler(...)
stratified_sampler(...)
```

Purpose: Generate trial schedules from conditions and sample size plans.

In the minimal version, the generated script uses bounded loops directly.

### 9.2 Persistence tools

```text
save_trial_result(...)
save_evaluation_result(...)
save_observation(...)
save_artifact(...)
load_trial_results(...)
```

Purpose: Save and reload experiment records, observations, raw outputs, and reports.

In the minimal version, results stay in memory.

### 9.3 Result reuse tools

```text
get_cached_trials(...)
resolve_cached_trials(...)
compute_trial_fingerprint(...)
```

Purpose: Detect previously completed matching trials and avoid duplicate expensive runs.

Dropped from MVP.

### 9.4 Domain backend tools

```text
run_domain_cli(...)
load_external_manifest(...)
validate_external_backend(...)
```

Purpose: Connect to external projects through CLI or subprocess boundaries.

This is the future answer to dependency conflicts.

### 9.5 Character Lab evaluator tools

```text
llm_as_judge(...)
framing_turn_level_evaluator(...)
dialogue_level_fallback_evaluator(...)
source_grounding_evaluator(...)
role_consistency_evaluator(...)
dialogue_balance_evaluator(...)
```

Purpose: Turn Character Lab `TakeResult` outputs into structured observations.

These are future tools for the real dramatic dialogue domain.

### 9.6 Literature / RAG tools

```text
retrieve_relevant_literature(...)
retrieve_statistical_guidance(...)
retrieve_domain_notes(...)
```

Purpose: Ground experiment design, evaluator choice, and terminology in prior knowledge.

Out of scope for the minimal version.

### 9.7 Advanced statistics tools

```text
compute_effect_size(...)
compute_confidence_interval(...)
run_t_test(...)
run_mann_whitney(...)
run_bootstrap(...)
power_analysis(...)
```

Purpose: Support more serious statistical analysis after the basic workflow is stable.

### 9.8 Report audit tools

```text
check_report_overclaiming(...)
check_statistical_language(...)
check_evidence_consistency(...)
```

Purpose: Make report critique more structured.

In the current version, the analyser LLM can include cautious report rules directly.

---

## 10. Architecture audit

### 10.1 Resolved inconsistencies

The old `ctx` runtime API is removed from the minimal version.

Generated scripts now use direct approved names.

The rich `Observation` object is removed from the minimal version.

Observations are now condition-keyed scalar lists.

The hypothesis no longer appears at project start.

The hypothesis enters only inside Planner chat.

The Planner chat is now explicitly limited to three modes.

The system no longer assumes multiple hypotheses.

The minimal version supports one active hypothesis per session.

The generated script no longer computes statistics.

The Planner selects the statistic function.

The observation processor runs the selected statistic function.

The analyser LLM no longer receives raw guesses.

It receives deterministic statistics.

### 10.2 Remaining risks

The Planner is powerful and can still design a poor experiment.

LLM annotation can mislabel functions or fields.

Probe results may bias the Planner if treated as evidence.

In-process `exec` is not a real sandbox.

Direct function calls are readable but less strict than a `ctx` API.

The output convention is fragile.

The checker must enforce `trial_results` and `observations`.

Ollama may be unavailable.

Small sample size means reports must remain cautious.

The statistic function must match the selected observation method.

The Planner mode router may misclassify user intent.

### 10.3 Key checker responsibilities

The checker must enforce:

```text
no imports
no unknown names
no unknown functions
no unsafe builtins
no unbounded loops
only approved model constructors
only approved runner/evaluator calls
trial_results is filled
observations is filled
observations is condition-keyed
observations values are scalar bool/int/float
at least two conditions exist
selected statistic is compatible with evaluator output
script does not compute final report
script does not access files, DB, subprocess, or network directly
```

### 10.4 Minimal MVP claim

**labrat-sk demonstrates a chat-centered agentic workflow where a Planner reads an annotated typed domain, operates in three constrained modes, probes approved functions, designs an experiment from one user hypothesis, generates restricted Python code, receives deterministic and LLM-based review, waits for explicit CLI execution approval, executes the code in memory, processes condition-keyed scalar observations with a Planner-selected statistic function, and sends the result to an analyser LLM for a cautious report.**
