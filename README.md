# labrat-sk / Laborant

> This is an MVP of Laborant, not a completed production system.
>
> The intended user is a developer running experiments on their own codebase or controlled domain backend. The current implementation therefore prioritizes domain manifests, Planner tools, generated-script checking, subprocess execution, and report generation. It does not try to solve prompt-level jailbreak prevention as a primary problem.
>
> The demo domain is currently fixed to a simple math domain. It compares local language models on arithmetic tasks and structured-output behavior. Future versions should learn domain manifests from code and documentation, but arbitrary external domain loading is not implemented in this MVP.

## Problem it solves

Testing stochastic or semi-stochastic software is difficult because one output does not tell us much. 

A deterministic function can often be tested with a fixed input and an expected output. A stochastic system needs a different approach. We need repeated trials, clear conditions, observations, and statistics. This is especially relevant for systems that include LLM calls, agentic workflows, model-based evaluators, simulations, or other components whose outputs may vary between runs.

But rerunning the system is not the answer, as sampling always requires boilerplate, integration of external systems and tiering experiment designs.

For example:

- A small llm support classifier may route one card-dispute message correctly in a manual test, but fail across repeated examples with ambiguous wording, multilingual input, missing details, or overlapping categories.
- A fraud-scoring workflow may look reasonable for one transaction, but change behavior when amount, merchant category, country, customer history, device fingerprint, and time of day interact.
- A simulation may look stable in one run, but behave differently when viscosity, timestep, boundary conditions, initial velocity, and collision parameters are varied together.
- A physical measurement pipeline may work for a clean signal, but degrade when noise level, sampling rate, calibration drift, temperature, and filtering method change.
- A coding agent may fix one bug correctly, but fail when the repository is larger, tests are noisy, error messages are incomplete, or the task requires touching multiple files.
- A backend workflow may pass one happy-path request, but fail under retries, partial failures, slow dependencies, invalid payloads, or concurrent calls.

The tool helps design the experiment itself: choose variables, define conditions, fix controls, run probes, generate scripts, execute repeated trials, and compare hypotheses without rebuilding the whole test setup manually each time.

Laborant helps with this by guiding the user from an informal hypothesis to an executable experiment:

```text
hypothesis
↓
experiment design
↓
generated script
↓
script check
↓
execution
↓
observations
↓
statistics
↓
report
```

The goal is to make exploratory testing more explicit, repeatable, inspectable, and statistically aware, eventually leading to hypothesis 

## What Laborant is

Laborant is a Streamlit and LangGraph application for designing and running small experiments over stochastic software domains.

The user describes what they want to test in natural language. A Planner agent reads a typed domain manifest, proposes an experiment design, probes approved domain functions, generates a Python experiment script, checks the script, executes it through a controlled runner, and produces a cautious report from the resulting observations and statistics.

Laborant combines:

- a chat-centered Planner agent
- a typed domain manifest
- controlled tool calls
- generated Python experiment scripts
- deterministic script checking
- subprocess-based script execution
- simple condition-level statistics
- an analyser LLM for the final report
- optional LangSmith tracing

It is not a general statistical platform. It is not a production sandbox. It is an MVP that demonstrates an agentic workflow for moving from informal testing to structured experiment runs.

## Future direction: domain learning from code and documentation

The current MVP uses a fixed simple math domain with a prepared manifest. In the intended full version, Laborant should be able to learn a developer's domain from code, documentation, type signatures, schemas, and examples.

The goal is not to train a new model. The goal is to build a structured domain manifest automatically or semi-automatically.

Laborant would inspect the project and identify:

- available domain objects
- callable functions and services
- parameters that can be varied
- parameters that should be controlled
- functions that can run trials
- functions that can evaluate outputs
- valid values, ranges, and constraints
- useful observations and statistics

From this, Laborant would create or propose a manifest. The Planner would then use that manifest to design experiments: choose variables, define conditions, fix controls, run probes, generate checked scripts, execute repeated trials, and compare multiple hypotheses.

This is the larger idea behind the project. Laborant should become a laboratory helper that understands the experimental surface of a codebase and helps the developer move from informal tryouts to structured investigation.

## Demo domain

The current demo domain is `toy_math_domain`.

It tests how language models answer arithmetic prompts under different conditions. The domain is intentionally small, because the goal of the project is to demonstrate the workflow clearly: manifest, hypothesis, experiment design, probes, generated script, checker, execution, observations, statistics, and report.

The domain exposes three model contracts:

- `ArithmeticOperation`
- `ProblemPresentation`
- `MathModelResult`

The main runner is:

```text
run_math_model(operation, presentation, model, provider, timeout_seconds)
```

The evaluators are:

```text
evaluate_exact_answer(result)
evaluate_format_compliance(result)
```

The Planner can vary or control fields such as:

- left operand
- right operand
- arithmetic operation
- prompt wording
- answer format
- distractor sentence
- model name
- provider
- timeout

Typical experiment parameters include:

```text
operation.operation ∈ {add, subtract, multiply}
presentation.wording ∈ {plain, word_problem}
presentation.answer_format ∈ {integer_only, json}
presentation.include_distractor ∈ {false, true}
model ∈ {llama3.2:3b, mistral:7b, ...}
```

## Installation

This project assumes Python 3.13 or newer.

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

Install the local packages in editable mode:

```powershell
python -m pip install -e packages\lab-core
python -m pip install -e packages\toy-math-domain
python -m pip install -e packages\labrat-sk
```

The `labrat-sk` package depends on:

```text
lab-core
toy-math-domain
langchain-core
langgraph
pydantic>=2
streamlit
streamlit-code-editor
```

You also need the model backend you plan to use.

For the default local toy-domain runs, install and run Ollama, then pull the models used in your experiments:

```powershell
ollama pull llama3.2:3b
ollama pull mistral:7b
```

The Planner and analyser use a hosted model provider by default, because the Planner requires native tool-calling support.

## Configuration

Create a local `.env` file in the project root.

Do not commit real keys.

```env
# Application settings
APP_ENV=development
DEBUG=false

# Hosted LLM provider used by the Planner and Analyser
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Optional LangSmith tracing
LANGSMITH_API_KEY=
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

`OPENROUTER_API_KEY` is required when the configured Planner or analyser model uses OpenRouter.

The default `LabratSettings` use OpenRouter for both Planner and analyser:

```text
planner provider: openrouter
analyser provider: openrouter
planner temperature: 0
analyser temperature: 0
```

The Planner provider must support native tool calling. The app rejects Ollama as the Planner provider because the Planner needs tool binding.

Non-secret settings can be configured through `settings.json`.

Example:

```json
{
  "labrat": {
    "planner": {
      "provider": "openrouter",
      "model": "openai/gpt-5.4",
      "temperature": 0,
      "max_tokens": 2000,
      "prompt_path": "prompts/labrat_planner_stage3.md"
    },
    "analyser": {
      "provider": "openrouter",
      "model": "openai/gpt-5.4",
      "temperature": 0,
      "max_tokens": 1200,
      "prompt_path": "prompts/labrat_analyser.md"
    },
    "limits": {
      "max_graph_loop_iterations": 12,
      "max_probe_calls": 20,
      "max_script_save_attempts": 20,
      "script_execution_timeout_seconds": 120.0
    },
    "langsmith": {
      "enabled": false,
      "project_name": "labrat-sk",
      "run_name_prefix": "labrat",
      "include_payloads": false
    }
  }
}
```

To enable LangSmith tracing:

```json
{
  "labrat": {
    "langsmith": {
      "enabled": true,
      "project_name": "labrat-sk",
      "run_name_prefix": "labrat",
      "include_payloads": false
    }
  }
}
```

By default, script payloads are redacted from LangSmith metadata unless payload inclusion is explicitly enabled.

## Running the app

From the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run packages\labrat-sk\src\labrat_streamlit\app.py
```

With logging:

```powershell
.\.venv\Scripts\streamlit.exe run packages\labrat-sk\src\labrat_streamlit\app.py -- --log-level INFO
```

Streamlit should print a local URL, usually:

```text
http://localhost:8501
```

The app title is:

```text
Laborant. Your in-house scientist for domain experimentation.
```

The main UI sections are:

- status row
- domain setup
- workflow details
- Planner chat
- actions

The status row shows:

```text
Domain
Script
Execution
Report
```

The main action buttons are:

```text
Load domain
Generate script
Execute
Generate report
```

## How it works

Laborant has two main layers:

1. A domain runtime layer.
2. A Planner workflow layer.

The domain runtime exposes a typed interface to the Planner. It provides:

- a domain manifest
- a model registry
- a function registry
- annotated variables
- annotated runner and evaluator functions

The Planner workflow uses LangGraph. On each user command, the graph runs the Planner. When the Planner calls a tool, the tool node executes the requested action and returns the result back to the Planner.

The practical workflow looks like this:

```text
User opens app
↓
User clicks Load domain
↓
Planner reads the hardwired domain manifest
↓
User enters a hypothesis
↓
Planner resolves an experiment design
↓
Planner may run probes
↓
User clicks Generate script
↓
Planner writes a Python experiment script
↓
Checker validates the script
↓
User clicks Execute
↓
Script runner executes the checked script in a subprocess
↓
User clicks Generate report
↓
Analyser LLM writes a cautious report
```

The generated script is not executed automatically. The user must explicitly click **Execute** after the script has passed the checker.

## Features

### Planner chat

The Planner chat is the main interface. The user can ask questions, state a hypothesis, ask about the domain, request a script, and continue with a new experiment.

The chat is supported by tool calls rather than plain text only.

### Action buttons

The UI currently exposes four main actions:

```text
Load domain
Generate script
Execute
Generate report
```

The buttons are shortcuts for the main workflow. The Planner chat remains the conceptual center of the app.

### Domain manifest view

After loading the domain, the UI shows that the hardwired domain is connected.

The app displays:

- number of models
- number of functions
- number of variables
- full domain manifest in an expander

### Experiment design view

When the Planner resolves an experiment design, the UI can show it as structured JSON.

The design includes:

- hypothesis
- selected runner
- selected evaluator
- independent variable
- conditions
- controls
- selected statistic function
- replicates per condition
- rationale

### Probes

The Planner can run small probe calls before generating the final script.

A probe is not the final experiment. It is a sanity check that the selected runner and evaluator are callable and return the expected kind of output.

For example, the Planner may call:

```text
run_math_model(...)
evaluate_format_compliance(...)
```

Then it uses the result to decide whether the experiment design is viable.

### Script generation

The Planner generates a Python experiment script.

The script normally:

- defines conditions
- fixes controls
- varies one experiment parameter
- runs trials
- stores raw outputs in `trial_results`
- stores scalar observations in `observations`
- computes simple statistics in `statistics`

The generated script is visible in the UI before execution.

### Script checker

Before execution, the generated script is checked by a deterministic AST checker.

The checker rejects unsafe or unsupported code patterns such as:

- imports
- unknown calls
- unsafe builtins
- `while` loops
- user-defined functions
- user-defined classes
- lambdas
- `try` blocks
- dunder attribute access
- undeclared helper calls

The checker is not a complete security sandbox. It is a safety and structure gate for the generated script.

### Script execution

Checked scripts are executed in a spawned subprocess with a timeout.

The runner performs a fresh script check before execution. This prevents execution if the stored script was changed after checking.

The runner expects the script to produce:

```text
trial_results
observations
statistics
```

The execution result is stored in the session and shown in the UI.

### Statistics

The current statistic functions include:

```text
boolean_rate_by_condition
numeric_mean_by_condition
numeric_standard_deviation_by_condition
```

Boolean rates are used for evaluators such as:

```text
evaluate_exact_answer
evaluate_format_compliance
```

Numeric statistics are available for future numeric observation tasks.

### Report generation

After successful execution, the analyser LLM generates a report.

The report receives:

- hypothesis
- experiment design
- conditions
- selected runner
- selected evaluator
- selected statistic function
- observations
- statistics
- trial results as audit context

The analyser is instructed not to recompute or override the supplied statistics.

The report uses one of these verdict labels:

```text
Supported
Not supported
Inconclusive
```

The report must not say that the hypothesis is proven.

### Optional LangSmith tracing

Laborant can optionally send traces to LangSmith.

When enabled, the app can tag Planner and analyser runs with project and session metadata.

Script payloads are redacted from tracing metadata by default unless payload inclusion is explicitly enabled.

## Architecture

### Package boundaries

The project is split into several packages:

```text
packages/
  lab-core/
  toy-math-domain/
  labrat-sk/
```

`labrat-sk` owns the Labrat runtime, Planner graph, script checker, script runner, analyser flow, and Streamlit UI.

`toy-math-domain` owns the demo arithmetic domain.

`lab-core` owns shared provider, LLM, config, and runtime helpers.

`labrat-sk` must not import `char_lab`. The Character Lab project was the broader motivation, but it is not part of this Sprint 3 demo runtime.

### Main modules

Expected package layout:

```text
packages/labrat-sk/
  pyproject.toml
  README.md
  src/
    labrat_sk/
      __init__.py
      analyser.py
      domain.py
      graph.py
      manifest.py
      models.py
      planner.py
      planner_tools.py
      script_runner.py
      settings.py
      statistics.py
      tracing.py
      workflow.py
    labrat_streamlit/
      app.py
      components.py
      state.py
      styles.css
```

### Data contracts

`labrat_sk.models` contains the main Pydantic contracts.

Important objects include:

```text
RawManifest
AnnotationOverlay
DomainManifest
DomainRuntime
ExperimentDesign
ConditionDefinition
ProbeRunnerResult
ProbeEvaluatorResult
ScriptCheckResult
ExecutionResult
ReportResult
LabratSessionState
WorkflowCommand
```

The central session object is `LabratSessionState`.

It stores:

- session id
- workflow status
- chat messages
- visible tool events
- domain manifest
- experiment design
- current script
- latest script check
- latest probes
- latest execution result
- latest report

### Domain runtime

The demo domain is loaded through:

```text
load_toy_math_domain_runtime()
```

This produces a `DomainRuntime` containing:

```text
domain_manifest
model_registry
function_registry
```

The domain manifest is built from:

```text
RawManifest + AnnotationOverlay
```

The raw manifest is generated from explicit model and function registries. The annotation overlay adds semantic roles such as independent variable, control variable, runner, and evaluator.

### Planner tools

The Planner has five tools:

```text
read_domain
resolve_experiment_design
run_probe_runner
run_probe_evaluator
save_script
```

Tool purpose:

| Tool | Purpose |
|---|---|
| `read_domain` | Load or reload the hardwired domain manifest. |
| `resolve_experiment_design` | Validate and store one complete experiment design. |
| `run_probe_runner` | Run an approved domain runner with explicit inputs. |
| `run_probe_evaluator` | Run an approved evaluator on explicit or latest runner output. |
| `save_script` | Save a Planner-authored script and run internal checks. |

### LangGraph flow

The Planner graph is compact:

```text
START
↓
initialize
↓
planner
↓
tools
↓
planner
↓
END
```

The graph routes from `planner` to `tools` only when the Planner returns tool calls.

The `tools` node executes tool calls and appends visible tool events to the session.

The graph has limits for safety:

- maximum graph loop iterations
- maximum probe calls
- maximum script save attempts

### Workflow orchestration

The Streamlit UI does not call the low-level graph directly. It queues user actions as `WorkflowCommand` objects.

Main command kinds:

```text
chat
load_domain
generate_script
execute
generate_report
repair_script_after_execution_failure
```

The workflow layer handles the command and decides whether to:

- run the Planner graph
- execute the checked script
- generate the analyser report
- return an error message

### Script execution model

Execution uses a subprocess.

Before execution:

1. The session must contain a current script.
2. The latest script check must have passed.
3. The runner performs a fresh check.
4. The timeout must be positive.

During execution:

1. A child process is spawned.
2. The script is executed with restricted globals.
3. The child process returns a structured payload through a queue.
4. The parent validates the result.

The allowed globals include:

- approved domain models
- approved domain functions
- approved statistic functions
- limited safe builtins such as `range` and `sum`

The runner validates that the script produced:

```text
trial_results
observations
statistics
```

`observations` must be a condition-keyed object where each value is a list of scalar observations:

```text
dict[str, list[bool | int | float]]
```

`statistics` must be an object.

## Example workflow

This example uses the hardwired toy arithmetic domain.

### 1. Load the domain

Start the Streamlit app and click **Load domain**.

Laborant loads `toy_math_domain` and shows the available runner, evaluators, variables, and statistic functions.

The demo domain exposes:

- one runner: `run_math_model`
- two evaluators: `evaluate_exact_answer` and `evaluate_format_compliance`
- candidate variables such as operands, arithmetic operation, prompt wording, answer format, distractor flag, and model name
- boolean and numeric statistic functions

In a recorded test run, the UI showed:

```text
Domain: connected
Script: ready
Execution: completed
Report: generated
Models: 3
Functions: 3
Variables: 6
```

### 2. Enter a hypothesis

Example hypothesis:

```text
mistral:7b achieves higher exact-answer accuracy than llama3.2:3b on 2-digit multiplication tasks with a distractor sentence and JSON-only answer format.
```

The Planner turns this into an experiment design:

```text
Independent variable:
- model

Conditions:
- model_llama: llama3.2:3b
- model_mistral: mistral:7b

Controls:
- operation.operation = multiply
- presentation.answer_format = json
- presentation.include_distractor = true
- provider = ollama
- timeout_seconds = 30.0

Evaluator:
- evaluate_exact_answer

Statistic:
- boolean_rate_by_condition

Replicates:
- 10 per condition

Within-script variation:
- different 2-digit operand pairs across samples
```

This turns a broad model-comparison claim into a concrete experiment. The two models are compared on the same task type, with the same evaluator, the same prompt constraints, and the same number of trials.

### 3. Generate the script

Click **Generate script**.

Laborant asks the Planner to generate a Python experiment script. The script is saved only after it passes the internal checker.

For this experiment, the generated script:

- runs both model conditions
- uses 10 varied 2-digit multiplication problems per model
- requires a JSON-only answer format
- includes a distractor sentence
- stores raw model outputs in `trial_results`
- stores exact-answer evaluator results in `observations`
- computes `boolean_rate_by_condition(observations)`

### 4. Execute the checked script

Click **Execute**.

Laborant executes the checked script through the script runner.

The runner collects:

```text
trial_results
observations
statistics
```

The key observation structure is condition-based:

```python
observations = {
    "model_llama": [...],
    "model_mistral": [...]
}
```

Each observation is a boolean value produced by `evaluate_exact_answer`.

### 5. Generate the report

Click **Generate report**.

In this example, the supplied statistics showed:

```text
llama3.2:3b exact-answer rate: 0.8
mistral:7b exact-answer rate: 0.7
```

The observation vectors matched the reported rates:

```text
llama3.2:3b: 8 correct, 2 incorrect
mistral:7b: 7 correct, 3 incorrect
```

The analyser returned:

```text
Verdict: Not supported
```

The hypothesis predicted that `mistral:7b` would outperform `llama3.2:3b`. The observed result did not support that. Under these exact test conditions, `llama3.2:3b` had a slightly higher exact-answer rate.

The report also avoided overclaiming. It did not say that one model is generally better than the other. It treated the result as task-specific and exploratory. The difference between `0.8` and `0.7` is small, and each condition used only 10 trials.

### What the example shows

This example demonstrates the intended use of Laborant:

```text
informal model-comparison claim
↓
controlled experiment design
↓
generated executable script
↓
checked execution
↓
condition-level observations
↓
simple statistics
↓
cautious report
```

It also shows why the workflow is useful. The final report does not merely repeat the numbers. It explains what was tested, what was controlled, what was measured, why the hypothesis was not supported, and what should be tested next.

### Suggested next experiment

The generated report suggested a stronger follow-up experiment:

```text
Run a larger factorial study crossing model with distractor presence or absence and answer format.
```

A future experiment could compare:

```text
model:
- llama3.2:3b
- mistral:7b

distractor:
- absent
- present

answer format:
- integer_only
- json
```

This would test whether model differences depend on distractor pressure or structured-output requirements, rather than treating model quality as one flat number.

## Project structure

Typical repository structure:

```text
packages/
  lab-core/
    src/
      lab_core/
        config.py
        llm/
        models.py
        runtime_logging.py

  toy-math-domain/
    src/
      toy_math_domain/
        ...

  labrat-sk/
    pyproject.toml
    README.md
    src/
      labrat_sk/
        __init__.py
        analyser.py
        domain.py
        graph.py
        manifest.py
        models.py
        planner.py
        planner_tools.py
        script_runner.py
        settings.py
        statistics.py
        tracing.py
        workflow.py
      labrat_streamlit/
        app.py
        components.py
        state.py
        styles.css

prompts/
  labrat_planner_stage3.md
  labrat_analyser.md

tests/
  labrat_sk/
  labrat_streamlit/
```

### Important files

| File | Purpose |
|---|---|
| `labrat_streamlit/app.py` | Streamlit UI entrypoint. |
| `labrat_streamlit/state.py` | Streamlit session state and command queue. |
| `labrat_streamlit/components.py` | UI labels, status rendering helpers, chat and issue formatting. |
| `labrat_sk/models.py` | Pydantic contracts for manifests, workflow state, tools, scripts, execution, and reports. |
| `labrat_sk/domain.py` | Loads the hardwired toy math domain runtime. |
| `labrat_sk/manifest.py` | Builds raw manifests and applies annotation overlays. |
| `labrat_sk/planner.py` | Planner prompt rendering and tool schema binding. |
| `labrat_sk/graph.py` | LangGraph Planner loop. |
| `labrat_sk/planner_tools.py` | Planner tools, experiment design validation, probes, script checking. |
| `labrat_sk/script_runner.py` | Checked script execution in a subprocess. |
| `labrat_sk/statistics.py` | Approved statistic functions. |
| `labrat_sk/analyser.py` | Final report generation. |
| `labrat_sk/settings.py` | Labrat settings and configuration loading. |
| `labrat_sk/tracing.py` | Optional LangSmith tracing helpers. |
| `pyproject.toml` | Package metadata and dependencies. |

## Safety model

Laborant uses several safety and control layers.

### 1. Hardwired domain runtime

The Planner does not get arbitrary access to the Python project.

It sees a manifest and can call only approved domain functions through tools.

The current demo domain is hardwired through `load_toy_math_domain_runtime()`.

### 2. Explicit model and function registries

The domain runtime exposes approved Pydantic models and approved callable functions through registries.

Generated scripts may use approved names such as:

```text
ArithmeticOperation
ProblemPresentation
run_math_model
evaluate_exact_answer
evaluate_format_compliance
boolean_rate_by_condition
```

They may not freely import or access arbitrary project code.

### 3. Experiment design validation

Before saving the experiment design, the app validates:

- domain manifest is loaded
- selected runner exists
- selected evaluator exists, unless a script-local evaluator is explicitly justified
- selected independent variable exists
- selected control variables exist
- at least two conditions exist
- condition ids are non-empty and unique
- each condition provides the independent variable
- statistic function exists
- replicate count is positive

### 4. Script checker

The generated Python script is checked before execution.

The checker rejects:

```text
imports
while loops
user-defined functions
user-defined classes
lambdas
try blocks
unsafe calls
unknown calls
unknown method calls
dunder attribute access
undeclared script-local evaluator helpers
```

Allowed calls are limited to:

- approved domain model constructors
- approved domain functions
- approved statistic functions
- small safe builtins such as `range` and `sum`
- limited list and dictionary methods such as `append`, `extend`, `items`, `keys`, and `values`

### 5. Fresh check before execution

The runner performs a fresh script check immediately before execution.

A script that was checked earlier but later changed will not execute unless it still passes the checker.

### 6. Subprocess execution with timeout

Scripts are executed in a spawned subprocess.

This gives the app a way to terminate long-running scripts after the configured timeout.

### 7. Restricted globals

The script receives a restricted global namespace.

The namespace includes:

- safe builtins
- approved domain models
- approved domain functions
- approved statistic functions

The generated script does not receive normal unrestricted Python globals.

### 8. Output validation

After execution, the runner validates the script outputs.

The script must produce:

```text
trial_results
observations
statistics
```

`observations` must be a condition-keyed dictionary:

```text
dict[str, list[bool | int | float]]
```

`statistics` must be a dictionary-like object.

### Important safety note

This is not a production-grade sandbox.

The checker, subprocess, timeout, and restricted globals reduce risk and enforce project structure, but they should not be treated as secure isolation for hostile code.

For production use, script execution should move to a stronger sandbox such as a locked-down container, separate worker service, or isolated execution environment with file system and network restrictions.

## Limitations

### Hardwired demo domain

The current app is built around one hardwired toy math domain.

There is no general external domain upload yet. The architecture is designed around manifests and registries, but the current UI does not support arbitrary domain packages.

### Small sample sizes

The demo experiments often use 10 trials per condition.

This is useful for fast exploration, but it is not enough for strong statistical claims.

Reports should be read as exploratory summaries, not proof.

### Simple statistics

The current statistics are deliberately simple:

- boolean rate by condition
- numeric mean by condition
- numeric standard deviation by condition

There are no confidence intervals, hypothesis tests, bootstrap estimates, effect sizes, power analysis, or correction for multiple comparisons.

### Single primary evaluator

The current flow is strongest when the experiment has one primary evaluator.

The example makes the limitation visible: format compliance and arithmetic correctness are different outcomes. A better future experiment would measure them separately.

### Evaluator fragility

Experiments over LLM output are only as good as their evaluators.

An exact-answer evaluator may fail because the model calculated incorrectly, because it formatted the output differently, or because the parser was stricter than expected. Future versions should expose evaluator diagnostics more clearly.

### Prompt and model dependence

Results depend heavily on:

- model availability
- local Ollama setup
- provider behavior
- prompt wording
- answer format
- evaluator strictness
- timeout settings

A result from one local setup should not be generalized without replication.

### Not production sandboxed

Generated scripts are checked and executed in a subprocess, but this is not a fully secure sandbox.

The project is suitable as a Sprint 3 prototype and architectural demonstration, not as a safe execution environment for untrusted users.

### No persistence

Session state currently lives in memory through Streamlit session state.

There is no database, run history, artifact storage, or result reuse layer in the current MVP.

### No authentication

The current app is a local development tool.

It has no user accounts, authentication, authorization, or multi-user isolation.

## Tests

Focused checks from the package README:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
.venv\Scripts\python.exe -m ruff check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit
```

General checks used in the wider repository may include:

```powershell
ruff format .
ruff check .
pytest -q
pyright
```

Run the most relevant focused tests before submitting:

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
```

## Reflection and future work

### What works

The current project demonstrates the core agentic loop:

```text
user hypothesis
↓
Planner experiment design
↓
tool probes
↓
generated script
↓
script checker
↓
explicit user execution
↓
subprocess runner
↓
observations and statistics
↓
analyser report
```

The most important success is that the Planner is not only a chatbot. It is a tool-calling workflow controller. It can inspect the domain, resolve an experiment design, run probes, save a script, and react to execution problems.

The Streamlit UI also gives the user useful visibility into the process:

- domain state
- script state
- execution state
- report state
- tool events
- experiment design
- current script
- checker issues
- execution result
- Planner chat

### What the example run shows

The example run shows a complete workflow: domain connected, script ready, execution completed, and report generated.

It also shows that the report does not overstate the result. The hypothesis was not supported, but the analyser did not turn that into a broad model ranking. It explained that the result was task-specific, based on a small sample, and limited to the tested prompt conditions.

### What should be improved next

The next improvements should focus on making the experiments more trustworthy.

#### 1. Separate multiple observation dimensions

Many LLM experiments need more than one outcome.

For arithmetic tasks, at least two outcomes are useful:

```text
format compliance
numeric correctness
```

The current system can run one primary evaluator cleanly, but future versions should support multiple evaluators per trial.

#### 2. Add stronger statistics

Future statistic tools could include:

```text
confidence intervals
effect sizes
bootstrap intervals
binomial uncertainty estimates
paired comparisons
power analysis
```

This would make reports less dependent on raw point estimates.

#### 3. Add a real sandbox

The current checker and subprocess runner are appropriate for a local prototype, but not for hostile code.

A future version should execute generated scripts in a stronger sandbox:

```text
container worker
restricted file system
network controls
resource limits
separate service process
```

#### 4. Add persistence

Future sessions should be saved.

Useful persistent artifacts would include:

```text
domain manifest
hypothesis
experiment design
generated script
checker result
execution result
observations
statistics
report
```

This would make experiments reproducible and easier to compare.

#### 5. Learn domains from code and documentation

The current domain is hardwired. A future version should support external domain manifests and domain packages, but the larger goal is more ambitious: Laborant should help create those manifests from a developer's codebase and documentation.

A possible workflow:

```text
inspect code and documentation
identify domain models, functions, parameters, and constraints
propose a raw manifest
ask the developer to confirm or edit annotations
validate the manifest
start Planner session
run probes
generate experiments
compare hypotheses
```

This would make Laborant less of a one-off script assistant and more of a reusable laboratory helper for a specific software domain.

#### 6. Improve evaluator debugging

Evaluator problems are common in LLM testing.

The UI should make evaluator behavior easier to inspect by showing:

```text
raw model output
parsed answer
expected answer
evaluator decision
reason for failure
```

This would make it much easier to distinguish model failure from evaluator failure.

#### 7. Add result export

Useful export formats:

```text
JSON
CSV
Markdown report
experiment bundle
```

A saved experiment bundle could contain the design, script, observations, statistics, report, and metadata.

#### 8. Add model selection UI

The current model names are part of the experiment design. A future UI could expose available local Ollama models and hosted provider models.

This would reduce typing errors and make model comparison easier.

### Final note

Laborant is a small but complete prototype.

It does not try to be a full statistical platform. It demonstrates a focused idea: an AI agent can help a user move from an informal hypothesis to a checked, executable, inspectable experiment over a stochastic domain.
