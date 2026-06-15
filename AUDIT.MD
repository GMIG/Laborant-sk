## Executive summary

The core MVP shape is coherent: package boundaries are enforced, the planner/tool/runner/analyser flow is testable, and the current local checks are green: `201 passed`, `ruff check .` passed, and `pyright` reported `0 errors`.

The risky part is not syntax quality. It is experiment trust. A script can be marked “ready” without proving it matches the resolved experiment design, and execution accepts caller-supplied statistics without recomputing them. That can seriously misrepresent results. Before submission, fix parent-side result validation, backend-failure accounting, and planner/report error handling.

## Critical issues

[x] 1. Severity: critical  
   File/component: [script_runner.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/script_runner.py:147), [analyser.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/analyser.py:56)  
   Problem: execution validates only that `observations` is `dict[str, list[bool|int|float]]` and `statistics` is a dict. It does not verify condition IDs, replicate counts, selected statistic, or consistency between observations and statistics.  
   Why it matters: a generated script can output observations for `wrong_condition` and fabricated `statistics`; the analyser is then instructed to trust supplied statistics.  
   Minimal fix: after execution, validate observation keys against `ExperimentDesign.conditions`, validate list lengths against `replicates_per_condition`, recompute `selected_statistic_function_name` in the parent process, and reject or overwrite mismatched script statistics.

[next sprint] 2. Severity: high  
   File/component: [planner_tools.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/planner_tools.py:195)  
   Problem: `save_script` sets phase to `script_ready` when the AST checker passes, but the checker does not require `trial_results`, `observations`, or `statistics`. I confirmed `check_saved_script("trial_results = []")` passes.  
   Why it matters: the UI can show “ready” for a script that is guaranteed to fail at execution.  
   Minimal fix: make `check_saved_script` enforce required top-level assignments, or rename the state to “safety checked” and only show “ready” after structural contract checks pass.

[next sprint] 3. Severity: high  
   File/component: [planner_tools.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/planner_tools.py:96), [runner.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/toy-math-domain/src/toy_math_domain/runner.py:29), [evaluators.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/toy-math-domain/src/toy_math_domain/evaluators.py:52)  
   Problem: `run_math_model` converts provider/model failures into `MathModelResult(success=False)`, but `run_probe_runner` marks the probe successful if no exception was raised, and evaluators ignore `result.success`.  
   Why it matters: backend failures, missing Ollama models, API errors, and timeouts can be counted as wrong answers or format failures. That misstates model quality.  
   Minimal fix: treat `MathModelResult.success=False` as infrastructure failure in probes and scripts; track failure counts separately from evaluator observations.

[next sprint] 4. Severity: high  
   File/component: [workflow.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/workflow.py:164), [graph.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/graph.py:88), [planner.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/planner.py:142)  
   Problem: planner-client construction and graph invocation are not caught. Missing API key, unsupported model, provider failure, or planner exception can bubble into Streamlit.  
   Why it matters: this can break the live demo instead of producing a recoverable chat/UI error.  
   Minimal fix: catch planner setup/invoke errors in `_run_planner_command`, append an assistant error message, set `last_error`, and avoid losing the pending user command.

[next sprint] 5. Severity: medium  
   File/component: [planner_tools.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/planner_tools.py:259)  
   Problem: experiment-design validation checks names and counts, but not allowed values, scalar types, required controls, or whether the selected statistic matches the evaluator observation type.  
   Why it matters: invalid designs can pass and fail later in probes/scripts, or produce misleading statistics.  
   Minimal fix: validate `condition.values` and `control_values` against manifest `allowed_values` and type names; require all non-default runner inputs to be controlled or varied.

[next sprint] 6. Severity: medium  
   File/component: [analyser.py](C:/Users/Ivan/_dev/TURING_AIE/Lab_workspace/packages/labrat-sk/src/labrat_sk/analyser.py:92)  
   Problem: analyser output is trusted if the LLM returns text. There is no post-validation for required sections, allowed verdict labels, or banned overclaiming language.  
   Why it matters: prompt constraints reduce risk but do not guarantee a valid report.  
   Minimal fix: parse the Markdown enough to require the expected sections and exact verdict label; reject reports containing “proven” or missing required sections.

## Architectural issues

- `labrat_sk.domain` hardwires `toy_math_domain`; graph/workflow construction defaults also load it directly. That is fine for Sprint 3 but makes “external domains later” a replacement task, not just a manifest upload.
- Session state is mutated in place through the graph. It works, but it makes replay, persistence, and debugging harder because state transitions are implicit side effects.
- The checker and runner duplicate policy: allowed helper names exist in both `planner_tools.py` and `script_runner.py`. Future helper changes can drift.
- Streamlit state defines `OPERATION_IN_PROGRESS_KEY` and `LAST_ERROR_KEY`, but they are not used for button disabling or error recovery.
- README/settings mismatch: README and code defaults show `openai/gpt-5.4`, while checked-in `settings.json` uses `openai/gpt-5.2`. Also README describes LangSmith as optional/default false, while `settings.json` enables it.

## Safety issues

- The checker is an AST gate, not a sandbox. It blocks imports, unsafe calls, dunder attributes, and unknown calls, but it does not prevent memory exhaustion, huge payloads, expensive loops, or API spend through approved domain functions.
- Subprocess timeout is useful for MVP, but there are no memory limits, filesystem isolation, network controls, or process-tree controls.
- Approved domain functions can perform network calls. A generated script can call `run_math_model` many times until the global timeout stops it.
- LangSmith redaction only sanitizes metadata keys named `script`; planner prompts include serialized session state and latest tool results, which can include scripts/results. With tracing enabled in `settings.json`, scripts may still appear in trace inputs.
- Prompt injection is partly contained by tool schemas and AST checks, but user text is still injected into planner prompts and can push the planner toward bad experiment design or resource-heavy scripts.

## Experiment validity issues

- Observations are not tied to resolved conditions or replicate counts.
- Statistics are not recomputed from observations by trusted code.
- Infrastructure failure is not separated from model failure.
- Exact-answer evaluation conflates wrong arithmetic, invalid format, parser strictness, and empty/error output.
- Reports rely on point estimates only. No confidence intervals, uncertainty estimates, paired design checks, or effect sizes.
- The analyser is told not to recompute statistics, which is good for consistency only if the supplied statistics are trusted.

## Missing tests

Minimal high-value additions:

- `test_check_saved_script_requires_required_output_assignments`
- `test_execute_checked_script_rejects_unknown_condition_keys`
- `test_execute_checked_script_rejects_replicate_count_mismatch`
- `test_execute_checked_script_rejects_or_recomputes_inconsistent_statistics`
- `test_run_probe_runner_marks_math_result_success_false_as_probe_failure`
- `test_evaluate_exact_answer_does_not_count_backend_failure_as_model_wrong_answer`
- `test_handle_labrat_command_catches_planner_client_errors`
- `test_generate_analyser_report_rejects_invalid_verdict_or_missing_sections`
- One fake-planner integration test for load domain -> resolve design -> save script -> execute -> report with validated condition IDs/statistics.

## Recommended fixes before submission

1. Add parent-side execution validation and trusted statistic recomputation.
2. Tighten `check_saved_script` so “script ready” means required outputs are present.
3. Separate backend/runtime failures from evaluator observations.
4. Catch planner/provider errors and show recoverable UI errors.
5. Post-validate analyser reports.
6. Align README, `settings.json`, and defaults; decide whether LangSmith should be enabled in committed settings.
7. Add the focused tests above before expanding functionality.