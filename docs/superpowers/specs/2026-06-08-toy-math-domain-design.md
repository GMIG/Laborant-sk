# Toy Math Domain Design

## Summary

Create a tiny standalone `toy_math_domain/` package that tests an LLM on simple arithmetic. The domain is intentionally small and inspectable: `ArithmeticOperation` defines the task, `ProblemPresentation` defines how the task is shown, `run_math_model` executes the model call through the existing provider dispatcher, and two evaluators separately measure correctness and output-format compliance.

## Goals

- Provide Pydantic v2 contracts for arithmetic tasks, presentations, model results, and observations.
- Build prompt variants from one `build_math_prompt(...)` function.
- Execute model calls with default model `llama3.2:3b`, while allowing either Ollama or OpenRouter providers.
- Reuse existing `char_lab` settings, LLM client construction, and runtime logging conventions where they fit.
- Demonstrate the full domain flow with a minimal LangGraph graph.
- Add no UI, database, corpus integration, session state, or broad architecture.

## Package Layout

- `toy_math_domain/__init__.py` exposes the small public API.
- `toy_math_domain/models.py` owns `ArithmeticOperation`, `ProblemPresentation`, `MathModelResult`, and `Observation`.
- `toy_math_domain/prompts.py` owns the single prompt builder.
- `toy_math_domain/evaluators.py` owns answer parsing, exact-answer evaluation, and format-compliance evaluation.
- `toy_math_domain/runner.py` owns provider-backed model execution and error handling.
- `toy_math_domain/graph.py` owns the LangGraph demo flow.
- `toy_math_domain/demo.py` provides a compact command-line demo table.
- `tests/toy_math_domain/test_math_domain.py` covers prompt building and evaluator behavior without requiring any external model provider.

## Data Contracts

`ArithmeticOperation` contains `a: int`, `b: int`, and `operation: Literal["add", "subtract", "multiply"]`.

`ProblemPresentation` contains `wording: Literal["plain", "word_problem"]`, `answer_format: Literal["integer_only", "json"]`, and `include_distractor: bool = False`.

`MathModelResult` contains the operation, presentation, model, prompt, raw output, success flag, optional error, and a metadata dictionary.

`Observation` contains `metric_name`, `value`, and optional `details`.

The models stay local to the toy package so the experiment does not expand `char_lab.models.py`.

## Prompt Behavior

`build_math_prompt(...)` is the only prompt builder. For `wording="plain"`, it uses the exact requested plain templates. For `wording="word_problem"`, it creates a short deterministic natural-language problem from the same `a`, `b`, and `operation`, then appends the same format instruction used by the plain prompt.

When `include_distractor=True`, the builder adds one irrelevant sentence that does not alter the task. The distractor is deterministic so tests remain stable.

## Runner Behavior

`run_math_model(...)` is synchronous and returns `MathModelResult`. It calls `build_math_prompt(...)`, loads project settings through `char_lab.config.load_settings()`, constructs a chat model through `char_lab.llm.client.build_chat_model(...)`, and invokes the model with `HumanMessage` content.

The required public call remains `run_math_model(operation, presentation, model="llama3.2:3b")`. The implementation will add an optional `provider: Literal["ollama", "openrouter"] = "ollama"` keyword after `model` so callers can run the same toy task against OpenRouter models without changing the rest of the domain. The default provider remains Ollama only to preserve the original zero-config local path. The runner uses `LLMSettings(provider=provider, model=model, temperature=0, max_tokens=64)` so it does not depend on the project actor-turn model settings. It uses `char_lab.runtime_logging.invocation_config(...)` with a toy phase name for consistent local logs.

The runner supports a small internal timeout. If the selected provider is unavailable, credentials are missing, the request times out, model construction fails, or invocation raises, the function returns `success=False` with the error string and any available metadata instead of raising.

## Evaluators

`evaluate_exact_answer(...)` computes the correct answer from the stored `ArithmeticOperation`, parses the raw output according to `ProblemPresentation.answer_format`, and returns an observation for correctness.

`evaluate_format_compliance(...)` checks only output shape. `integer_only` must be exactly an integer after trimming whitespace. `json` must parse as valid JSON with exactly an integer `"answer"` field.

The evaluators do not call models or mutate results.

## LangGraph Demo

`toy_math_domain.graph` defines a minimal state dictionary and a compiled graph with these nodes:

1. `prepare_task`
2. `run_model`
3. `evaluate_exact_answer`
4. `evaluate_format_compliance`
5. `collect_results`

The graph runs one arithmetic task end to end. It exists only to prove the toy domain can execute through LangGraph and remain planner-readable.

## Demo And Tests

`toy_math_domain.demo` creates several operations, runs them with `ProblemPresentation(wording="plain", answer_format="integer_only")`, evaluates each result, and prints a compact table. The demo defaults to the original local model, but it should expose simple arguments for `--provider` and `--model` so the same examples can run against OpenRouter.

Tests avoid external model providers. They directly check required prompt templates, word-problem variants, JSON/integer parsing, correctness observations, format-compliance observations, and graceful handling of fake failed results.

## Dependency Change

Add `langgraph` to `requirements.txt`. The local environment already has it installed, but the repository should declare the dependency because the toy graph imports it directly.

## Verification

After implementation, run the normal workflow in the local virtual environment:

- `ruff format .`
- `pytest -q`
- `ruff check .`
- `pyright`

The demo may be run separately and should tolerate unavailable providers or missing credentials by printing failed rows rather than crashing.
