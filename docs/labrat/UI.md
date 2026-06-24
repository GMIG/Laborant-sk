# labrat-sk Streamlit UI design, compressed

## Core UI decision

Use a single-page Streamlit app.

Use native Streamlit chat primitives:

```text
st.chat_message
st.chat_input
st.session_state
```

Do not use third-party chat components.

Use:

```text
st.file_uploader
```

for manifest upload above the chat.

Use:

```text
st.spinner
```

for long blocking operations.

Use:

```text
st.code
st.json
st.markdown
st.error
```

inside chat messages for scripts, manifests, statistics, reports, and errors.

The Planner chat is the actual interface. Buttons are only shortcuts.

## Layout

```text
labrat-sk

Status row:
Domain: not loaded / ready
Script: none / check failed / checked
Execution: not run / running / completed / failed
Report: not generated / generated

Domain setup:
[Upload annotated DomainManifest JSON]
[Upload raw DomainManifest JSON and annotate]
[Add .py file]

Planner chat history

Action buttons:
[Generate script] [Execute] [Generate report]

Chat input:
Ask the Planner a question, enter a hypothesis, or give an instruction...
```

No sidebar for MVP.

No logs.

No debug console.

## Domain setup

### Upload annotated DomainManifest JSON

User uploads a ready annotated manifest through `st.file_uploader`.

App validates JSON, stores it as active `domain_manifest`, sets status to ready, and prints the full manifest in chat.

### Upload raw DomainManifest JSON and annotate

User uploads raw manifest through `st.file_uploader`.

App validates JSON, runs annotation, builds annotated `DomainManifest`, stores it, sets status to ready, and prints the full annotated manifest in chat.

### Add .py file

Decorative for Sprint 3.

Chat response:

```text
Python file ingestion is not active in this demo yet. For now, please use a prepared DomainManifest JSON.
```

## Planner chat role

The chat is not only for entering a hypothesis.

The user can ask the Planner to:

```text
explain the loaded domain
list possible experiment parameters
suggest what can be tested
run one probe
run one evaluator test
inspect a result
generate the script
repair the script
explain checker failure
explain observations
explain statistics
rewrite or clarify the report
```

Example user messages:

```text
What can I test in this domain?
Run one plain multiplication probe.
Evaluate that result.
Generate script.
Please repair the script.
Explain the result.
```

Probe responses must state that probes are not part of the final experiment.

## Workflow buttons

There are three buttons:

```text
Generate script
Execute
Generate report
```

Buttons are never disabled.

If an action cannot proceed, the app writes a friendly chat message explaining what is missing.

Button clicks should appear in chat as user messages.

## Generate script

Button sends this command into Planner chat:

```text
Generate script
```

Planner resolves `ExperimentDesign` if missing, writes the script, calls
`save_script`, and prints both:

```text
ExperimentDesign
full generated script
```

The full script appears directly in chat as a code block.

## Execute

Button runs a guarded sequence:

```text
if saved script is checked: execute script
if saved script is not checked: stop and explain in chat
```

No separate Check button.

No separate Repair button.

If checker fails:

```text
The script did not pass the safety check, so I did not run it.

Please ask me to repair the script in the chat.
```

Repair happens through Planner chat.

The saved script computes statistics during execution. There is no separate
Calculate statistics button in the simplified workflow.

## Generate report

Button requires script-produced statistics.

It sends:

```text
hypothesis
ExperimentDesign
observations
statistics
```

to the analyser LLM.

The final report appears as a normal assistant chat message.

## Chat message model

Store typed messages in `st.session_state.chat_messages`.

Minimal message shape:

```text
role: user | assistant
kind: text | manifest_json | proposal | script | script_check_result | execution_result | probe_result | probe_observation | observations | statistics | report | error
content: any
```

Rendering:

```text
text -> st.markdown
manifest_json -> st.json
proposal -> st.markdown
script -> st.code(language="python")
script_check_result -> st.json or friendly markdown
execution_result -> st.json or friendly markdown
probe_result -> friendly markdown
probe_observation -> friendly markdown
observations -> st.json plus short markdown
statistics -> markdown plus optional st.json
report -> st.markdown
error -> st.error
```

## Long operations

Every blocking operation uses two signals.

First, append a friendly assistant message to chat.

Second, show a spinner during the operation.

Example:

```text
I’m generating the experiment proposal and script...
[spinner: Generating script...]
I generated the full script. Please review it before execution.
```

Do not use persistent technical logs.

Do not show raw tool traces.

## Hypothesis editing

User may change the hypothesis after script generation.

When this happens, keep:

```text
domain_manifest
chat_messages
previous visible messages
```

Update:

```text
hypothesis
active_hypothesis_id
```

Clear active downstream state:

```text
experiment_design
current_script
latest_script_check
execution_result
trial_results
observations
statistics
report
latest_probe_result
latest_probe_observation
```

Chat message:

```text
You changed the hypothesis. I’ll keep the previous script in the chat history, but the active experiment now needs a new proposal and script.
```

## Minimal Streamlit session state

```text
chat_messages

domain_manifest
domain_manifest_status
manifest_source_type

hypothesis
active_hypothesis_id

planner_messages
latest_runner_probe
latest_evaluator_probe

experiment_design

current_script
latest_script_check

execution_result
trial_results
observations

selected_statistic_function
statistics

report

current_status
operation_in_progress
last_error
```

## Backend mapping

Streamlit remains thin.

```text
Upload annotated manifest
→ load annotated manifest service

Upload raw manifest
→ load raw manifest
→ annotation node
→ build DomainManifest

Chat input
→ planner_chat node
→ possible tool calls
→ state update
→ chat response

Generate script button
→ planner_chat command: Generate script

Execute button
→ execute_script if saved script is checked

Generate report button
→ analyser LLM
```

The UI must not duplicate Planner logic, checker logic, script execution,
statistics logic, or tool orchestration.

## Final claim

The UI is a single-page Streamlit chat-first tool-using agent interface.

It lets the user load a domain, explore it through conversation, run probes,
state or revise a hypothesis, generate checked code, execute checked code that
computes statistics, and receive a cautious report.

Buttons are shortcuts. The Planner chat is the actual interface.
