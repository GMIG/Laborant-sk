# Labrat Implementation Roadmap

> **Roadmap note:** This is a staged checkpoint roadmap, not an executable task-by-task implementation plan. Write a detailed implementation plan for each stage only after the previous stage has been implemented and reviewed.

**Goal:** Implement Labrat through small, reviewable vertical slices that can each run independently before the next backend layer is added.

**Architecture:** Start with a Streamlit-only shell, then connect one backend capability at a time: domain manifest, Planner graph with stubs, checked-script execution, and evaluator/statistics behavior. Each stage must pause for user review before the next detailed implementation plan is written.

**Tech Stack:** Python 3, Streamlit, Pydantic v2, LangGraph, LangChain, existing `char_lab` LLM client helpers, pytest, ruff, pyright.

---

## References

- Design spec: [2026-06-09-labrat-sk-streamlit-design.md](../specs/2026-06-09-labrat-sk-streamlit-design.md)
- Stage 1 detailed implementation plan: [2026-06-10-labrat-streamlit-shell.md](2026-06-10-labrat-streamlit-shell.md)

## Guiding Rule

Do not build later stages while executing an earlier stage.

Each stage should satisfy:

- runnable locally;
- tests for new non-UI logic;
- no unrelated refactors;
- no skipped review checkpoint;
- no broad backend scaffolding before the stage needs it.

## Stage 1: Streamlit Shell

Detailed plan:

[2026-06-10-labrat-streamlit-shell.md](2026-06-10-labrat-streamlit-shell.md)

Purpose:

- Create `labrat_streamlit`.
- Run `streamlit run labrat_streamlit/app.py`.
- Show the final shell layout without backend integration.
- Prove UI state, chat rendering, action buttons, and blocking spinner behavior.

In scope:

- `labrat_streamlit/__init__.py`
- `labrat_streamlit/state.py`
- `labrat_streamlit/components.py`
- `labrat_streamlit/app.py`
- `tests/labrat_streamlit/`

Out of scope:

- `labrat_sk`
- LangGraph
- DomainManifest
- Planner
- Executor
- Evaluator/statistics

Review checkpoint:

- User runs the Streamlit shell.
- User reviews `labrat_streamlit` code and tests.
- Do not write the detailed Stage 2 plan until Stage 1 is approved.

## Stage 2: DomainManifest And DomainRuntime

Purpose:

- Add the hardwired toy-domain interface and real domain manifest layer.
- Keep UI simple: show domain status and optionally display the manifest.

Likely scope:

- Add `LABRAT_MODELS`, `LABRAT_FUNCTIONS`, and `LABRAT_DOMAIN_DESCRIPTION` to `toy_math_domain`.
- Create initial `labrat_sk` package.
- Add `labrat_sk.models`.
- Add `labrat_sk.manifest`.
- Add `labrat_sk.domain`.
- Build `load_toy_math_domain_runtime()`.
- Add deterministic toy annotation overlay.
- Add tests for raw manifest extraction, overlay merge, and runtime registries.
- Wire `labrat_streamlit` to show `Domain: ready` from the real runtime.

Runnability target:

- `streamlit run labrat_streamlit/app.py` shows a ready hardwired toy domain.
- Tests prove `DomainManifest` can be built without LLM calls or API keys.

Review checkpoint:

- User reviews all `labrat_sk` model/manifest/domain code.
- User confirms the manifest shape before Planner graph work begins.

## Stage 3: Planner Graph With Execution And Analyser Stubs

Purpose:

- Add the LangGraph shell and Planner interaction loop while keeping actual experiment execution isolated.
- Let the user interact with the Planner in Streamlit before script execution exists.

Likely scope:

- Add `labrat_sk.graph`.
- Add `labrat_sk.workflow`.
- Add `labrat_sk.planner`.
- Add `labrat_sk.tracing` for optional LangSmith config and no-op behavior.
- Add Planner tool/state routing for:
  - read domain;
  - resolve experiment design;
  - run probe runner;
  - run probe evaluator;
  - save script.
- Add stub user-command nodes for:
  - execute checked script;
  - generate report.
- Show visible `LabratToolEvent` messages in Streamlit.

Runnability target:

- User can enter a hypothesis in the UI.
- Planner can ask clarifying questions or propose domain-supported alternatives.
- Planner can run probe-style interactions.
- Planner can write and save a script.
- `save_script` checks the script internally and returns checker feedback to the Planner.
- Execute/report buttons clearly report that those backend parts are still stubbed.

Review checkpoint:

- User reviews graph state, node naming, routers, tool gates, and Streamlit event rendering.
- User confirms Planner behavior before real execution is connected.

## Stage 4: Restricted Script Executor

Purpose:

- Implement checked-script execution independently and test it with emulated scripts and state.

Likely scope:

- Add `labrat_sk.script_runner`.
- Add or expand `ExecutionResult`.
- Build restricted namespace from `DomainRuntime`.
- Run checked scripts that create `trial_results`, `observations`, and `statistics`.
- Validate execution output shape.
- Route execution failures into Planner feedback context.
- Require a second explicit Execute after a revised script is checked.
- Add tests with fake scripts and fake domain registries.

Runnability target:

- A test script can execute through the runner without the Planner.
- A Streamlit Execute action can run an approved/emulated checked script.
- Execution failure returns structured feedback instead of crashing.
- Script-produced statistics are visible after execution.

Review checkpoint:

- User reviews sandbox/checker boundary and runner behavior.
- User verifies the Execute UX and failure feedback loop.

## Stage 5: Checker Hardening And Execution Output Validation

Purpose:

- Harden the checker and execution validation after the full script-owned statistics path exists.

Likely scope:

- Require saved scripts to assign `trial_results`, `observations`, and `statistics`.
- Validate condition-key coverage when statically knowable.
- Validate runtime output shapes after execution.
- Expand evaluator scalar adaptation tests.
- Expand statistic metadata compatibility tests.

Runnability target:

- Invalid scripts fail earlier with precise checker errors.
- Executed scripts expose raw trial results, observations, and statistics.
- UI shows raw observations and script-produced statistics.

Review checkpoint:

- User reviews checker strictness, output validation, and statistics display.

## Stage 6: Real Analyser And End-To-End Polish

Purpose:

- Replace report stub with real analyser LLM and polish the full flow.

Likely scope:

- Add `labrat_sk.analyser`.
- Use Labrat-owned analyser settings with existing `char_lab` LLM client helper.
- Pass script-produced statistics and limitations into analyser prompt.
- Ensure analyser does not recompute statistics.
- Add tests with fake chat model.
- Run end-to-end manual Streamlit smoke test.

Runnability target:

- User can complete:
  - hypothesis;
  - Planner setup/probe;
  - script generation/checking;
  - explicit execution;
  - statistics;
  - analyser report.

Review checkpoint:

- User reviews final MVP behavior.
- Decide whether to plan manifest upload, external domain loading, or more advanced LangSmith/eval support next.

## Planning Discipline

After each stage:

1. Stop implementation.
2. Summarize files changed and checks run.
3. Ask the user to review.
4. Only after approval, write the next detailed implementation plan under `docs/superpowers/plans/`.

The next detailed plan after Stage 1 should be:

```text
docs/superpowers/plans/2026-06-10-labrat-domain-runtime.md
```
