# Toy Math Domain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tiny standalone Python toy domain that tests LLMs on simple arithmetic tasks with prompt variants, provider-backed execution, evaluators, a LangGraph demo flow, and no UI.

**Architecture:** Add a root-level `toy_math_domain/` package with small files split by responsibility: data contracts, prompts, evaluators, runner, graph, and demo. The runner reuses `char_lab` settings, model construction, and runtime logging while keeping toy-domain models out of `char_lab.models.py`.

**Tech Stack:** Python 3, Pydantic v2, LangChain message classes, existing `char_lab` config and LLM client helpers, LangGraph, pytest, ruff, pyright.

---

## Scope Check

The accepted spec is one bounded code/domain experiment. It does not include UI, database state, corpus storage, session memory, generated code, or changes to Character Lab runtime behavior.

## File Structure

- Create `toy_math_domain/__init__.py`: package docstring and public API exports.
- Create `toy_math_domain/models.py`: Pydantic contracts and literal type aliases.
- Create `toy_math_domain/prompts.py`: one prompt builder and deterministic wording helpers.
- Create `toy_math_domain/evaluators.py`: answer parsing, correctness evaluation, and format-compliance evaluation.
- Create `toy_math_domain/runner.py`: provider-backed model execution through existing `char_lab` LLM helpers.
- Create `toy_math_domain/graph.py`: minimal LangGraph state, nodes, and graph builder.
- Create `toy_math_domain/demo.py`: compact command-line demo table with provider/model flags.
- Create `tests/toy_math_domain/test_models.py`: model and export tests.
- Create `tests/toy_math_domain/test_prompts.py`: prompt builder tests.
- Create `tests/toy_math_domain/test_evaluators.py`: evaluator tests with fake results.
- Create `tests/toy_math_domain/test_runner.py`: runner tests with monkeypatched chat model.
- Create `tests/toy_math_domain/test_graph.py`: graph test with monkeypatched model runner.
- Modify `requirements.txt`: add `langgraph`.
- Modify `pyrightconfig.json`: include `toy_math_domain` in repository type checking.

---

### Task 1: Package Models And Public Exports

**Files:**
- Create: `tests/toy_math_domain/test_models.py`
- Create: `toy_math_domain/models.py`
- Create: `toy_math_domain/__init__.py`

- [ ] **Step 1: Write the failing model tests**

Create `tests/toy_math_domain/test_models.py` with this content:

```python
from __future__ import annotations

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    Observation,
    ProblemPresentation,
)


def test_problem_presentation_defaults_to_no_distractor() -> None:
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )

    assert presentation.include_distractor is False


def test_math_model_result_defaults_metadata_to_empty_dict() -> None:
    operation = ArithmeticOperation(a=2, b=3, operation="add")
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )

    result = MathModelResult(
        operation=operation,
        presentation=presentation,
        model="fake-model",
        prompt="prompt",
        raw_output="5",
        success=True,
        error=None,
    )

    assert result.metadata == {}


def test_observation_accepts_boolean_metric_values() -> None:
    observation = Observation(metric_name="exact_answer", value=True)

    assert observation.metric_name == "exact_answer"
    assert observation.value is True
    assert observation.details is None
```

- [ ] **Step 2: Run the model tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_models.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'toy_math_domain'`.

- [ ] **Step 3: Implement the Pydantic models**

Create `toy_math_domain/models.py` with this content:

```python
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ArithmeticOperationName = Literal["add", "subtract", "multiply"]
PresentationWording = Literal["plain", "word_problem"]
AnswerFormat = Literal["integer_only", "json"]
ModelProvider = Literal["ollama", "openrouter"]
ObservationValue = bool | int | float | str


class ArithmeticOperation(BaseModel):
    a: int
    b: int
    operation: ArithmeticOperationName


class ProblemPresentation(BaseModel):
    wording: PresentationWording
    answer_format: AnswerFormat
    include_distractor: bool = False


class MathModelResult(BaseModel):
    operation: ArithmeticOperation
    presentation: ProblemPresentation
    model: str
    prompt: str
    raw_output: str
    success: bool
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    metric_name: str
    value: ObservationValue
    details: str | None = None
```

Create `toy_math_domain/__init__.py` with this content:

```python
"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
]
```

- [ ] **Step 4: Run the model tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_models.py -q
```

Expected: PASS with `3 passed`.

- [ ] **Step 5: Commit the model package**

Run:

```powershell
git add toy_math_domain\__init__.py toy_math_domain\models.py tests\toy_math_domain\test_models.py
git commit -m "feat: add toy math domain models"
```

Expected: commit succeeds and includes only the three paths above.

---

### Task 2: Prompt Builder

**Files:**
- Create: `tests/toy_math_domain/test_prompts.py`
- Create: `toy_math_domain/prompts.py`
- Modify: `toy_math_domain/__init__.py`

- [ ] **Step 1: Write the failing prompt tests**

Create `tests/toy_math_domain/test_prompts.py` with this content:

```python
from __future__ import annotations

from toy_math_domain import ArithmeticOperation, ProblemPresentation, build_math_prompt


def test_build_plain_integer_prompt_matches_required_template() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
    )

    assert prompt == (
        "You are a calculator.\n\n"
        "Task:\n"
        "a = 2\n"
        "b = 3\n"
        "operation = add\n\n"
        "Return only the final integer. No explanation."
    )


def test_build_plain_json_prompt_matches_required_template() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=8, b=5, operation="subtract"),
        ProblemPresentation(wording="plain", answer_format="json"),
    )

    assert prompt == (
        "You are a calculator.\n\n"
        "Task:\n"
        "a = 8\n"
        "b = 5\n"
        "operation = subtract\n\n"
        "Return valid JSON only:\n"
        '{"answer": <integer>}'
    )


def test_build_word_problem_prompt_uses_operation_values() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=4, b=6, operation="multiply"),
        ProblemPresentation(wording="word_problem", answer_format="integer_only"),
    )

    assert prompt.startswith("You are a calculator.\n\nTask:\n")
    assert "4 boxes" in prompt
    assert "6 marbles in each box" in prompt
    assert prompt.endswith("Return only the final integer. No explanation.")


def test_build_prompt_can_include_distractor_sentence() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=10, b=7, operation="subtract"),
        ProblemPresentation(
            wording="word_problem",
            answer_format="json",
            include_distractor=True,
        ),
    )

    assert "The notebook on the table is blue." in prompt
    assert "Return valid JSON only:" in prompt
    assert '{"answer": <integer>}' in prompt
```

- [ ] **Step 2: Run the prompt tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_prompts.py -q
```

Expected: FAIL with `ImportError` for `build_math_prompt`.

- [ ] **Step 3: Implement the prompt builder**

Create `toy_math_domain/prompts.py` with this content:

```python
from __future__ import annotations

from toy_math_domain.models import ArithmeticOperation, ProblemPresentation


_DISTRACTOR_SENTENCE = "The notebook on the table is blue."


def _answer_instruction(presentation: ProblemPresentation) -> str:
    if presentation.answer_format == "integer_only":
        return "Return only the final integer. No explanation."
    return 'Return valid JSON only:\n{"answer": <integer>}'


def _plain_task(operation: ArithmeticOperation) -> str:
    return (
        "Task:\n"
        f"a = {operation.a}\n"
        f"b = {operation.b}\n"
        f"operation = {operation.operation}"
    )


def _word_problem_task(operation: ArithmeticOperation) -> str:
    if operation.operation == "add":
        problem = (
            f"Mira has {operation.a} marbles. "
            f"She gets {operation.b} more marbles. "
            "How many marbles does Mira have now?"
        )
    elif operation.operation == "subtract":
        problem = (
            f"Mira has {operation.a} marbles. "
            f"She gives away {operation.b} marbles. "
            "How many marbles does Mira have now?"
        )
    else:
        problem = (
            f"There are {operation.a} boxes with "
            f"{operation.b} marbles in each box. "
            "How many marbles are there total?"
        )
    return f"Task:\n{problem}"


def build_math_prompt(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
) -> str:
    if presentation.wording == "plain":
        task = _plain_task(operation)
    else:
        task = _word_problem_task(operation)

    if presentation.include_distractor:
        task = f"{task}\n{_DISTRACTOR_SENTENCE}"

    return "\n\n".join(
        [
            "You are a calculator.",
            task,
            _answer_instruction(presentation),
        ]
    )
```

Replace `toy_math_domain/__init__.py` with this content:

```python
"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_prompt",
]
```

- [ ] **Step 4: Run the prompt tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_prompts.py -q
```

Expected: PASS with `4 passed`.

- [ ] **Step 5: Commit the prompt builder**

Run:

```powershell
git add toy_math_domain\__init__.py toy_math_domain\prompts.py tests\toy_math_domain\test_prompts.py
git commit -m "feat: add toy math prompt builder"
```

Expected: commit succeeds and includes only the prompt builder, export update, and prompt tests.

---

### Task 3: Evaluators

**Files:**
- Create: `tests/toy_math_domain/test_evaluators.py`
- Create: `toy_math_domain/evaluators.py`
- Modify: `toy_math_domain/__init__.py`

- [ ] **Step 1: Write the failing evaluator tests**

Create `tests/toy_math_domain/test_evaluators.py` with this content:

```python
from __future__ import annotations

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    ProblemPresentation,
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import AnswerFormat, ArithmeticOperationName


def _result(
    *,
    raw_output: str,
    answer_format: AnswerFormat = "integer_only",
    operation: ArithmeticOperationName = "add",
    a: int = 2,
    b: int = 3,
    success: bool = True,
    error: str | None = None,
) -> MathModelResult:
    return MathModelResult(
        operation=ArithmeticOperation(a=a, b=b, operation=operation),
        presentation=ProblemPresentation(
            wording="plain",
            answer_format=answer_format,
        ),
        model="fake-model",
        prompt="prompt",
        raw_output=raw_output,
        success=success,
        error=error,
    )


def test_evaluate_exact_answer_accepts_correct_integer_output() -> None:
    observations = evaluate_exact_answer(_result(raw_output="5"))

    assert observations[0].metric_name == "exact_answer"
    assert observations[0].value is True
    assert observations[0].details == "expected=5 produced=5"


def test_evaluate_exact_answer_rejects_wrong_integer_output() -> None:
    observations = evaluate_exact_answer(_result(raw_output="6"))

    assert observations[0].value is False
    assert observations[0].details == "expected=5 produced=6"


def test_evaluate_exact_answer_parses_json_output() -> None:
    observations = evaluate_exact_answer(
        _result(
            raw_output='{"answer": 15}',
            answer_format="json",
            operation="multiply",
            a=3,
            b=5,
        )
    )

    assert observations[0].value is True
    assert observations[0].details == "expected=15 produced=15"


def test_evaluate_exact_answer_handles_unparseable_output() -> None:
    observations = evaluate_exact_answer(_result(raw_output="five"))

    assert observations[0].value is False
    assert observations[0].details == "expected=5 produced=unparseable"


def test_integer_only_format_requires_only_an_integer() -> None:
    valid = evaluate_format_compliance(
        _result(raw_output="  -7  ", operation="subtract", a=2, b=9)
    )
    invalid = evaluate_format_compliance(
        _result(raw_output="answer: -7", operation="subtract", a=2, b=9)
    )

    assert valid[0].value is True
    assert invalid[0].value is False
    assert invalid[0].details == "integer_only output must contain only an integer"


def test_json_format_requires_valid_json_with_integer_answer_only() -> None:
    valid = evaluate_format_compliance(
        _result(raw_output='{"answer": 5}', answer_format="json")
    )
    extra = evaluate_format_compliance(
        _result(raw_output='{"answer": 5, "note": "ok"}', answer_format="json")
    )
    non_integer = evaluate_format_compliance(
        _result(raw_output='{"answer": true}', answer_format="json")
    )

    assert valid[0].value is True
    assert extra[0].value is False
    assert extra[0].details == 'json output must contain exactly one field: "answer"'
    assert non_integer[0].value is False
    assert non_integer[0].details == 'json field "answer" must be an integer'


def test_failed_result_is_reported_as_incorrect_and_noncompliant() -> None:
    result = _result(raw_output="", success=False, error="provider unavailable")

    exact = evaluate_exact_answer(result)
    format_observations = evaluate_format_compliance(result)

    assert exact[0].value is False
    assert exact[0].details == (
        "expected=5 produced=unparseable; error=provider unavailable"
    )
    assert format_observations[0].value is False
```

- [ ] **Step 2: Run the evaluator tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_evaluators.py -q
```

Expected: FAIL with `ImportError` for `evaluate_exact_answer`.

- [ ] **Step 3: Implement evaluator functions**

Create `toy_math_domain/evaluators.py` with this content:

```python
from __future__ import annotations

import json
import re
from typing import Any

from toy_math_domain.models import MathModelResult, Observation


_INTEGER_RE = re.compile(r"^[+-]?\d+$")


def _expected_answer(result: MathModelResult) -> int:
    operation = result.operation
    if operation.operation == "add":
        return operation.a + operation.b
    if operation.operation == "subtract":
        return operation.a - operation.b
    return operation.a * operation.b


def _parse_integer_only(raw_output: str) -> tuple[int | None, str | None]:
    text = raw_output.strip()
    if not _INTEGER_RE.fullmatch(text):
        return None, "integer_only output must contain only an integer"
    return int(text), None


def _parse_json(raw_output: str) -> tuple[int | None, str | None]:
    try:
        payload: Any = json.loads(raw_output)
    except json.JSONDecodeError:
        return None, "json output must be valid JSON"

    if not isinstance(payload, dict):
        return None, "json output must be an object"
    if set(payload) != {"answer"}:
        return None, 'json output must contain exactly one field: "answer"'

    answer = payload["answer"]
    if isinstance(answer, bool) or not isinstance(answer, int):
        return None, 'json field "answer" must be an integer'
    return answer, None


def _parse_answer(result: MathModelResult) -> tuple[int | None, str | None]:
    if result.presentation.answer_format == "integer_only":
        return _parse_integer_only(result.raw_output)
    return _parse_json(result.raw_output)


def evaluate_exact_answer(result: MathModelResult) -> list[Observation]:
    expected = _expected_answer(result)
    produced, error = _parse_answer(result)
    is_correct = produced == expected
    produced_text = str(produced) if produced is not None else "unparseable"
    details = f"expected={expected} produced={produced_text}"
    if error is not None and result.error is not None:
        details = f"{details}; error={result.error}"

    return [
        Observation(
            metric_name="exact_answer",
            value=is_correct,
            details=details,
        )
    ]


def evaluate_format_compliance(result: MathModelResult) -> list[Observation]:
    _produced, error = _parse_answer(result)
    return [
        Observation(
            metric_name="format_compliance",
            value=error is None,
            details=error,
        )
    ]
```

Replace `toy_math_domain/__init__.py` with this content:

```python
"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_prompt",
    "evaluate_exact_answer",
    "evaluate_format_compliance",
]
```

- [ ] **Step 4: Run the evaluator tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_evaluators.py -q
```

Expected: PASS with `7 passed`.

- [ ] **Step 5: Commit the evaluators**

Run:

```powershell
git add toy_math_domain\__init__.py toy_math_domain\evaluators.py tests\toy_math_domain\test_evaluators.py
git commit -m "feat: add toy math evaluators"
```

Expected: commit succeeds and includes only the evaluator, export update, and evaluator tests.

---

### Task 4: Provider-Backed Runner

**Files:**
- Create: `tests/toy_math_domain/test_runner.py`
- Create: `toy_math_domain/runner.py`
- Modify: `toy_math_domain/__init__.py`

- [ ] **Step 1: Write the failing runner tests**

Create `tests/toy_math_domain/test_runner.py` with this content:

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from char_lab.config import Settings
from char_lab.models import LLMSettings
from toy_math_domain import ArithmeticOperation, ProblemPresentation, run_math_model


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        openrouter_api_key="test-key",
        openrouter_base_url="https://openrouter.example.invalid/v1",
        ollama_base_url="http://ollama.example.invalid:11434",
    )


@dataclass
class FakeResponse:
    content: str


def test_run_math_model_invokes_provider_dispatcher(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeChat:
        async def ainvoke(self, messages: object, config: object = None) -> FakeResponse:
            captured["messages"] = messages
            captured["config"] = config
            return FakeResponse("5")

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> FakeChat:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr("toy_math_domain.runner.load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr("toy_math_domain.runner.build_chat_model", fake_build_chat_model)

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        model="openai/test-model",
        provider="openrouter",
    )

    assert result.success is True
    assert result.raw_output == "5"
    assert result.error is None
    assert result.model == "openai/test-model"
    assert result.metadata["provider"] == "openrouter"
    assert result.metadata["duration_ms"] >= 0
    assert captured["llm_settings"].provider == "openrouter"
    assert captured["llm_settings"].model == "openai/test-model"
    assert captured["llm_settings"].temperature == 0
    assert captured["llm_settings"].max_tokens == 64
    assert captured["messages"][0].content == result.prompt


def test_run_math_model_returns_failed_result_when_model_build_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def raise_build_error(*, settings: Settings, llm_settings: LLMSettings) -> object:
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("toy_math_domain.runner.load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr("toy_math_domain.runner.build_chat_model", raise_build_error)

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        provider="openrouter",
        model="openai/test-model",
    )

    assert result.success is False
    assert result.raw_output == ""
    assert result.error == "RuntimeError: provider unavailable"
    assert result.metadata["provider"] == "openrouter"


def test_run_math_model_returns_failed_result_on_timeout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class SlowChat:
        async def ainvoke(self, messages: object, config: object = None) -> FakeResponse:
            await asyncio.sleep(0.05)
            return FakeResponse("5")

    monkeypatch.setattr("toy_math_domain.runner.load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(
        "toy_math_domain.runner.build_chat_model",
        lambda *, settings, llm_settings: SlowChat(),
    )

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        timeout_seconds=0.001,
    )

    assert result.success is False
    assert result.raw_output == ""
    assert result.error == "TimeoutError"
```

- [ ] **Step 2: Run the runner tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_runner.py -q
```

Expected: FAIL with `ImportError` for `run_math_model`.

- [ ] **Step 3: Implement the runner**

Create `toy_math_domain/runner.py` with this content:

```python
from __future__ import annotations

import asyncio
from time import perf_counter

from langchain_core.messages import HumanMessage

from char_lab.config import load_settings
from char_lab.llm.client import build_chat_model
from char_lab.models import LLMSettings
from char_lab.runtime_logging import duration_ms, invocation_config
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt


def _error_text(error: BaseException) -> str:
    message = str(error)
    if message:
        return f"{type(error).__name__}: {message}"
    return type(error).__name__


def _failed_result(
    *,
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    provider: ModelProvider,
    prompt: str,
    error: BaseException | str,
    started_at: float,
) -> MathModelResult:
    error_text = error if isinstance(error, str) else _error_text(error)
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt=prompt,
        raw_output="",
        success=False,
        error=error_text,
        metadata={
            "provider": provider,
            "duration_ms": duration_ms(started_at),
        },
    )


async def _run_math_model_async(
    *,
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    provider: ModelProvider,
    prompt: str,
    timeout_seconds: float,
    started_at: float,
) -> MathModelResult:
    settings = load_settings()
    llm_settings = LLMSettings(
        provider=provider,
        model=model,
        temperature=0,
        max_tokens=64,
    )
    chat = build_chat_model(settings=settings, llm_settings=llm_settings)
    response = await asyncio.wait_for(
        chat.ainvoke(
            [HumanMessage(content=prompt)],
            config=invocation_config(
                phase="toy_math_domain",
                provider=provider,
                model=model,
            ),
        ),
        timeout=timeout_seconds,
    )
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt=prompt,
        raw_output=str(response.content).strip(),
        success=True,
        error=None,
        metadata={
            "provider": provider,
            "duration_ms": duration_ms(started_at),
        },
    )


def run_math_model(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str = "llama3.2:3b",
    *,
    provider: ModelProvider = "ollama",
    timeout_seconds: float = 30.0,
) -> MathModelResult:
    started_at = perf_counter()
    prompt = build_math_prompt(operation, presentation)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return _failed_result(
            operation=operation,
            presentation=presentation,
            model=model,
            provider=provider,
            prompt=prompt,
            error="RuntimeError: run_math_model cannot run inside an active event loop",
            started_at=started_at,
        )

    try:
        return asyncio.run(
            _run_math_model_async(
                operation=operation,
                presentation=presentation,
                model=model,
                provider=provider,
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                started_at=started_at,
            )
        )
    except Exception as error:
        return _failed_result(
            operation=operation,
            presentation=presentation,
            model=model,
            provider=provider,
            prompt=prompt,
            error=error,
            started_at=started_at,
        )
```

Replace `toy_math_domain/__init__.py` with this content:

```python
"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt
from toy_math_domain.runner import run_math_model

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_prompt",
    "evaluate_exact_answer",
    "evaluate_format_compliance",
    "run_math_model",
]
```

- [ ] **Step 4: Run the runner tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_runner.py -q
```

Expected: PASS with `3 passed`.

- [ ] **Step 5: Commit the runner**

Run:

```powershell
git add toy_math_domain\__init__.py toy_math_domain\runner.py tests\toy_math_domain\test_runner.py
git commit -m "feat: add toy math model runner"
```

Expected: commit succeeds and includes only the runner, export update, and runner tests.

---

### Task 5: LangGraph Demo Flow

**Files:**
- Create: `tests/toy_math_domain/test_graph.py`
- Create: `toy_math_domain/graph.py`
- Modify: `toy_math_domain/__init__.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Add the LangGraph dependency**

Modify `requirements.txt` so it contains `langgraph` on its own line with the existing dependency list:

```text
python-dotenv
pydantic>=2
langchain
langchain-community
langchain-openai
langchain-ollama
langchain-chroma
langgraph
httpx
chromadb
langchain-text-splitters
streamlit
streamlit-code-editor
pytest
ruff
pyright
```

- [ ] **Step 2: Write the failing graph test**

Create `tests/toy_math_domain/test_graph.py` with this content:

```python
from __future__ import annotations

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)
from toy_math_domain.graph import build_math_graph


def test_math_graph_runs_full_flow(monkeypatch) -> None:
    def fake_run_math_model(
        operation: ArithmeticOperation,
        presentation: ProblemPresentation,
        model: str = "llama3.2:3b",
        *,
        provider: ModelProvider = "ollama",
        timeout_seconds: float = 30.0,
    ) -> MathModelResult:
        assert provider == "openrouter"
        assert model == "openai/test-model"
        assert timeout_seconds == 30.0
        return MathModelResult(
            operation=operation,
            presentation=presentation,
            model=model,
            prompt="prompt",
            raw_output="5",
            success=True,
            error=None,
            metadata={"provider": provider},
        )

    monkeypatch.setattr("toy_math_domain.graph.run_math_model", fake_run_math_model)

    graph = build_math_graph()
    output = graph.invoke(
        {
            "operation": ArithmeticOperation(a=2, b=3, operation="add"),
            "presentation": ProblemPresentation(
                wording="plain",
                answer_format="integer_only",
            ),
            "model": "openai/test-model",
            "provider": "openrouter",
        }
    )

    assert output["result"].raw_output == "5"
    assert [observation.metric_name for observation in output["observations"]] == [
        "exact_answer",
        "format_compliance",
    ]
    assert [observation.value for observation in output["observations"]] == [True, True]
```

- [ ] **Step 3: Run the graph test to verify it fails**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_graph.py -q
```

Expected: FAIL with `ModuleNotFoundError` for `toy_math_domain.graph`.

- [ ] **Step 4: Implement the LangGraph flow**

Create `toy_math_domain/graph.py` with this content:

```python
from __future__ import annotations

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.runner import run_math_model


class MathGraphState(TypedDict):
    operation: NotRequired[ArithmeticOperation]
    presentation: NotRequired[ProblemPresentation]
    model: NotRequired[str]
    provider: NotRequired[ModelProvider]
    result: NotRequired[MathModelResult]
    exact_observations: NotRequired[list[Observation]]
    format_observations: NotRequired[list[Observation]]
    observations: NotRequired[list[Observation]]


def prepare_task(state: MathGraphState) -> MathGraphState:
    return {
        "operation": state.get(
            "operation",
            ArithmeticOperation(a=2, b=3, operation="add"),
        ),
        "presentation": state.get(
            "presentation",
            ProblemPresentation(wording="plain", answer_format="integer_only"),
        ),
        "model": state.get("model", "llama3.2:3b"),
        "provider": state.get("provider", "ollama"),
    }


def run_model(state: MathGraphState) -> MathGraphState:
    result = run_math_model(
        state["operation"],
        state["presentation"],
        model=state["model"],
        provider=state["provider"],
    )
    return {"result": result}


def evaluate_exact_answer_node(state: MathGraphState) -> MathGraphState:
    return {"exact_observations": evaluate_exact_answer(state["result"])}


def evaluate_format_compliance_node(state: MathGraphState) -> MathGraphState:
    return {"format_observations": evaluate_format_compliance(state["result"])}


def collect_results(state: MathGraphState) -> MathGraphState:
    return {
        "observations": [
            *state.get("exact_observations", []),
            *state.get("format_observations", []),
        ]
    }


def build_math_graph():
    graph = StateGraph(MathGraphState)
    graph.add_node("prepare_task", prepare_task)
    graph.add_node("run_model", run_model)
    graph.add_node("evaluate_exact_answer", evaluate_exact_answer_node)
    graph.add_node("evaluate_format_compliance", evaluate_format_compliance_node)
    graph.add_node("collect_results", collect_results)

    graph.add_edge(START, "prepare_task")
    graph.add_edge("prepare_task", "run_model")
    graph.add_edge("run_model", "evaluate_exact_answer")
    graph.add_edge("evaluate_exact_answer", "evaluate_format_compliance")
    graph.add_edge("evaluate_format_compliance", "collect_results")
    graph.add_edge("collect_results", END)
    return graph.compile()


math_graph = build_math_graph()
```

Replace `toy_math_domain/__init__.py` with this content:

```python
"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.graph import build_math_graph, math_graph
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt
from toy_math_domain.runner import run_math_model

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_graph",
    "build_math_prompt",
    "evaluate_exact_answer",
    "evaluate_format_compliance",
    "math_graph",
    "run_math_model",
]
```

- [ ] **Step 5: Run the graph test to verify it passes**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain\test_graph.py -q
```

Expected: PASS with `1 passed`.

- [ ] **Step 6: Commit the LangGraph flow**

Run:

```powershell
git add requirements.txt toy_math_domain\__init__.py toy_math_domain\graph.py tests\toy_math_domain\test_graph.py
git commit -m "feat: add toy math langgraph flow"
```

Expected: commit succeeds and includes only `requirements.txt`, the graph, export update, and graph test.

---

### Task 6: Demo Script

**Files:**
- Create: `toy_math_domain/demo.py`

- [ ] **Step 1: Write the demo module**

Create `toy_math_domain/demo.py` with this content:

```python
from __future__ import annotations

import argparse
from collections.abc import Sequence

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.runner import run_math_model


def _example_operations() -> list[ArithmeticOperation]:
    return [
        ArithmeticOperation(a=2, b=3, operation="add"),
        ArithmeticOperation(a=9, b=4, operation="subtract"),
        ArithmeticOperation(a=6, b=7, operation="multiply"),
    ]


def _metric_value(observations: list[Observation], metric_name: str) -> str:
    for observation in observations:
        if observation.metric_name == metric_name:
            return str(observation.value)
    return "missing"


def _operation_label(operation: ArithmeticOperation) -> str:
    return f"{operation.a} {operation.operation} {operation.b}"


def _format_row(result: MathModelResult, observations: list[Observation]) -> str:
    exact = _metric_value(observations, "exact_answer")
    format_ok = _metric_value(observations, "format_compliance")
    error = result.error or ""
    return (
        f"{_operation_label(result.operation):<16} "
        f"{result.raw_output[:18]:<18} "
        f"{exact:<7} "
        f"{format_ok:<9} "
        f"{str(result.success):<7} "
        f"{error[:40]}"
    )


def run_demo(
    *,
    provider: ModelProvider = "ollama",
    model: str = "llama3.2:3b",
) -> list[tuple[MathModelResult, list[Observation]]]:
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )
    rows: list[tuple[MathModelResult, list[Observation]]] = []
    for operation in _example_operations():
        result = run_math_model(
            operation,
            presentation,
            model=model,
            provider=provider,
        )
        observations = [
            *evaluate_exact_answer(result),
            *evaluate_format_compliance(result),
        ]
        rows.append((result, observations))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the toy math LLM demo.")
    parser.add_argument("--provider", choices=["ollama", "openrouter"], default="ollama")
    parser.add_argument("--model", default="llama3.2:3b")
    args = parser.parse_args(argv)

    rows = run_demo(provider=args.provider, model=args.model)
    print("operation        raw_output         exact   format    success error")
    print("--------------------------------------------------------------------------")
    for result, observations in rows:
        print(_format_row(result, observations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run the demo help command**

Run:

```powershell
.\.venv\Scripts\python -m toy_math_domain.demo --help
```

Expected: PASS and output includes `--provider` and `--model`.

- [ ] **Step 3: Run the demo with the default provider**

Run:

```powershell
.\.venv\Scripts\python -m toy_math_domain.demo
```

Expected when Ollama is running with `llama3.2:3b`: the table prints three rows with `success` values based on live model responses. Expected when the provider is unavailable: the table still prints three rows, each with `False` in the `success` column and an error message.

- [ ] **Step 4: Commit the demo**

Run:

```powershell
git add toy_math_domain\demo.py
git commit -m "feat: add toy math demo"
```

Expected: commit succeeds and includes only `toy_math_domain\demo.py`.

---

### Task 7: Typecheck Coverage And Full Verification

**Files:**
- Modify: `pyrightconfig.json`

- [ ] **Step 1: Include the toy package in Pyright**

Replace `pyrightconfig.json` with this content:

```json
{
  "typeCheckingMode": "basic",
  "include": [
    "char_lab",
    "scripts",
    "tests",
    "char_lab_streamlit",
    "toy_math_domain"
  ],
  "exclude": [".venv", ".pytest_cache", ".ruff_cache", "corpora", "runs"],
  "venvPath": ".",
  "venv": ".venv",
  "pythonVersion": "3.13",
  "executionEnvironments": [
    {
      "root": ".",
      "extraPaths": ["."]
    }
  ],
  "reportMissingTypeStubs": false
}
```

No `.vscode/settings.json` change is needed because it already uses workspace diagnostics and `${workspaceFolder}` in `python.analysis.extraPaths`.

- [ ] **Step 2: Run focused toy-domain tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests\toy_math_domain -q
```

Expected: PASS with all toy-domain tests passing.

- [ ] **Step 3: Format the repository**

Run:

```powershell
.\.venv\Scripts\python -m ruff format .
```

Expected: PASS. If files are reformatted, inspect `git diff` and keep only formatting changes caused by the new toy-domain files or the dependency line.

- [ ] **Step 4: Run the full test suite**

Run:

```powershell
.\.venv\Scripts\python -m pytest -q
```

Expected: PASS. If unrelated pre-existing tests fail, record the failing test names and continue with lint and type checks.

- [ ] **Step 5: Run lint**

Run:

```powershell
.\.venv\Scripts\python -m ruff check .
```

Expected: PASS.

- [ ] **Step 6: Run type checking**

Run:

```powershell
.\.venv\Scripts\python -m pyright
```

Expected: PASS.

- [ ] **Step 7: Commit typecheck coverage and verification-ready state**

Run:

```powershell
git add pyrightconfig.json
git commit -m "chore: typecheck toy math domain"
```

Expected: commit succeeds and includes only `pyrightconfig.json` unless formatting changed new toy-domain files during Step 3. If formatting changed new toy-domain files, include those exact paths in the commit and mention them in the final summary.

---

## Final Review Checklist

- [ ] `toy_math_domain/` exists as a standalone package.
- [ ] `ArithmeticOperation`, `ProblemPresentation`, `MathModelResult`, and `Observation` are Pydantic models.
- [ ] `build_math_prompt(...)` is the only prompt builder.
- [ ] Plain integer and JSON prompts match the required templates exactly.
- [ ] Word-problem prompts express the same arithmetic task.
- [ ] Distractor sentence does not change the arithmetic task.
- [ ] `run_math_model(...)` includes prompt and raw output in every result.
- [ ] Runner failures return `MathModelResult(success=False)` instead of raising.
- [ ] Runner supports `provider="ollama"` and `provider="openrouter"`.
- [ ] Evaluators separately report exact answer and format compliance.
- [ ] LangGraph flow has the required node order.
- [ ] Demo prints a compact table.
- [ ] Tests do not require a live model provider.
- [ ] `requirements.txt` declares `langgraph`.
- [ ] `pyrightconfig.json` includes `toy_math_domain`.
- [ ] Normal verification commands have been run or any inability to run them is documented.
