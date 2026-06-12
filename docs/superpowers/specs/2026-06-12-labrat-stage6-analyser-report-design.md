# Labrat Stage 6 Analyser Report Design

## Goal

Add a lightweight real analyser path for Labrat. After the user clicks
`Generate report`, Labrat should run one focused LLM call that receives the
experiment hypothesis, compact experiment design context, script execution
results, script-produced observations/statistics, and raw trial results as audit
context. The analyser writes a cautious scientific Markdown report, stores it in
session state, and shows it in chat.

This stage skips Stage 5 checker hardening. It relies on the existing execution
runner's runtime validation that a successful execution result contains
`trial_results`, `observations`, and `statistics`.

## Non-Goals

- Do not send generated script code to the analyser.
- Do not let the analyser compute new statistics or override supplied
  statistics.
- Do not add an analyser Planner tool.
- Do not route report generation through the Planner graph.
- Do not generate design-only reports before execution.
- Do not add report persistence or run history.

## Architecture

Stage 6 adds a small backend analyser boundary instead of extending the Planner
graph.

New or changed components:

- `labrat_sk.analyser`
  - Builds compressed analyser input.
  - Renders the analyser prompt.
  - Calls one chat model through `char_lab.llm.client.build_chat_model`.
  - Returns a `ReportResult`.
- `prompts/labrat_analyser.md`
  - Tight scientific prompt.
  - Requires an IMRaD-lite Markdown report.
  - Forbids "proven" language and statistic recomputation.
- `LabratSettings.analyser_llm`
  - Separate from `planner_llm`.
  - Uses normal chat invocation without native tool binding.
- `LabratSessionState.latest_report`
  - Stores the latest report result for UI status and future Planner context.
- `workflow.handle_labrat_command(... kind="generate_report" ...)`
  - Validates report preconditions.
  - Calls the analyser.
  - Stores the report.
  - Appends the report to chat.
- `labrat_streamlit`
  - Continues to queue the existing `generate_report` command.
  - Shows Report status as `generated` when `latest_report.success is True`.
  - Renders report chat messages as Markdown.

## Data Flow

1. User clicks `Generate report`.
2. Streamlit queues `WorkflowCommand(kind="generate_report")`.
3. Workflow validates that the latest execution result exists and succeeded.
4. Workflow validates that experiment design, observations, and statistics are
   present.
5. The analyser builds compressed input from:
   - hypothesis;
   - independent variable;
   - conditions;
   - selected runner;
   - selected evaluator or script-local evaluator rationale;
   - selected statistic function;
   - replicates per condition;
   - observations;
   - statistics;
   - trial results;
   - report constraints.
6. The analyser renders `prompts/labrat_analyser.md`.
7. The analyser invokes the configured chat model once.
8. Workflow stores the returned `ReportResult` in `latest_report`.
9. Workflow appends a chat message with `kind="report"` and the report Markdown.
10. Later Planner calls receive `latest_report` through normal session-state
    prompt context.

## Report Input Rules

The analyser receives trial results, but trial results are raw audit context.
The analyser must not derive new metrics from them, recalculate outcomes, or use
selected trial examples as proof.

The prompt must include this rule:

```text
Use trial_results only as raw audit context. Do not compute new statistics from
it. Do not override the supplied statistics. Base the verdict on the supplied
statistics and observations.
```

The analyser input must not include the generated Python script body.

## Report Output

The report is fixed compressed Markdown, normally 250-400 words.

Required sections:

```text
## Verdict
## What Was Tested
## Results
## Interpretation
## Limitations / Criticism
## Recommendations
## Next Experiment
```

Allowed verdict labels:

- `Supported`
- `Not supported`
- `Inconclusive`

The report must not say the hypothesis is proven. It should say whether the
observed evidence supports, fails to support, or is inconclusive for the
hypothesis, given the method and limitations.

## Error Handling

`Generate report` is explicit and one-shot per click.

If there is no successful execution result:

- append an error chat message;
- do not call the analyser;
- leave `latest_report` unchanged.

If experiment design, observations, or statistics are missing:

- append a precise error chat message;
- do not call the analyser;
- leave `latest_report` unchanged.

If the analyser LLM call fails:

- return `ReportResult(success=False, error=...)`;
- append an error chat message;
- leave any previous successful `latest_report` unchanged.

If a report already exists and the user clicks `Generate report` again:

- regenerate from the current latest successful execution;
- overwrite `latest_report` only on success;
- append the new report to chat.

## Data Contracts

Add `ReportResult`:

```python
class ReportResult(BaseModel):
    success: bool
    content: str = ""
    error: str | None = None
    input_summary: dict[str, Any] = Field(default_factory=dict)
```

Add to `LabratSessionState`:

```python
latest_report: ReportResult | None = None
```

Add to `LabratSettings`:

```python
analyser_llm: LLMSettings
```

The analyser LLM default should use the existing OpenRouter default model style,
with `temperature=0`, a compact token limit, and prompt path
`prompts/labrat_analyser.md`.

## Testing

Add focused tests for:

- `ReportResult` model and `LabratSessionState.latest_report`.
- `LabratSettings.analyser_llm` defaults and `settings.json` loading.
- Analyser prompt rendering:
  - includes hypothesis, design summary, observations, statistics, and trial
    results;
  - excludes script code;
  - forbids recomputation;
  - forbids "proven" language.
- Analyser client behavior with a fake chat model:
  - returns Markdown content on success;
  - returns `ReportResult(success=False)` on LLM errors.
- Workflow behavior:
  - `generate_report` blocks before successful execution;
  - successful generation stores `latest_report`;
  - successful generation appends a `kind="report"` chat message;
  - regeneration overwrites `latest_report` on success.
- Streamlit behavior:
  - Report status changes to `generated`;
  - report chat messages render as Markdown.

## Runnability Target

The user can complete this full flow:

1. enter a hypothesis;
2. let the Planner load the domain, probe, design, and save a checked script;
3. explicitly execute the checked script;
4. see script-produced observations and statistics;
5. click `Generate report`;
6. receive a concise scientific report in chat.

## Stage 6 Review Checkpoint

After implementation, the user should review:

- analyser prompt tightness;
- whether the report is sufficiently compressed;
- whether verdict language avoids overclaiming;
- whether trial results are used only as audit context;
- whether report state appears in later Planner context.
