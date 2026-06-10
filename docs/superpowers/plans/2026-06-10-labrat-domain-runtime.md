# Labrat Domain Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Stage 2 of Labrat: a hardwired `toy_math_domain` Labrat interface, a generic `DomainManifest`, and a `DomainRuntime` loader that the Streamlit shell can show as ready.

**Architecture:** Keep `toy_math_domain` independent by exposing only explicit Labrat registries and a domain description. Add pure backend code under `labrat_sk` for manifest contracts, manifest extraction, deterministic toy annotation overlay, and the hardwired toy runtime loader. Keep Streamlit thin: it only calls the loader, stores the manifest JSON in UI state, and renders domain readiness.

**Tech Stack:** Python 3.13, Pydantic v2, pytest, ruff, pyright, existing Streamlit shell.

---

## Scope Check

This plan implements only Stage 2 from [2026-06-10-labrat-implementation-roadmap.md](2026-06-10-labrat-implementation-roadmap.md).

In scope:

- explicit `toy_math_domain` Labrat registries;
- initial `labrat_sk` package;
- Labrat manifest and runtime model contracts;
- raw manifest extraction from explicit registries;
- deterministic toy annotation overlay;
- `load_toy_math_domain_runtime()`;
- Streamlit domain status updated from the real runtime.

Out of scope:

- settings;
- LangSmith;
- LangGraph;
- planner chat behavior;
- probes;
- script generation;
- script checking;
- script execution;
- evaluator scalar adaptation;
- statistics;
- analyser.

## File Structure

Create:

- `labrat_sk/__init__.py`: package marker.
- `labrat_sk/models.py`: Labrat Pydantic contracts for manifest and runtime.
- `labrat_sk/manifest.py`: raw manifest extraction and overlay merge helpers.
- `labrat_sk/domain.py`: deterministic toy overlay and hardwired toy runtime loader.
- `tests/labrat_sk/test_models.py`: model contract tests.
- `tests/labrat_sk/test_manifest.py`: raw manifest and overlay tests.
- `tests/labrat_sk/test_domain.py`: hardwired runtime loader tests.

Modify:

- `toy_math_domain/__init__.py`: expose `LABRAT_MODELS`, `LABRAT_FUNCTIONS`, and `LABRAT_DOMAIN_DESCRIPTION`.
- `tests/toy_math_domain/test_labrat_interface.py`: verify toy domain exports the explicit Labrat interface.
- `labrat_streamlit/state.py`: add UI state for the active domain manifest.
- `labrat_streamlit/app.py`: load the hardwired toy runtime and render ready/error domain state.
- `tests/labrat_streamlit/test_state.py`: verify new manifest state default.
- `tests/labrat_streamlit/test_app.py`: verify the domain runtime connection helper.
- `pyrightconfig.json`: include `labrat_sk` and `labrat_streamlit` in project type checks.

Do not create:

- `labrat_sk/settings.py`
- `labrat_sk/graph.py`
- `labrat_sk/planner.py`
- `labrat_sk/probes.py`
- `labrat_sk/script_checker.py`
- `labrat_sk/script_runner.py`
- `labrat_sk/statistics.py`
- `labrat_sk/analyser.py`
- `labrat_sk/workflow.py`
- `tests/labrat_sk/test_graph.py`

---

### Task 1: Toy Domain Labrat Interface

**Files:**
- Modify: `toy_math_domain/__init__.py`
- Create: `tests/toy_math_domain/test_labrat_interface.py`

- [ ] **Step 1: Write failing interface tests**

Create `tests/toy_math_domain/test_labrat_interface.py`:

```python
from __future__ import annotations

from toy_math_domain import (
    LABRAT_DOMAIN_DESCRIPTION,
    LABRAT_FUNCTIONS,
    LABRAT_MODELS,
    ArithmeticOperation,
    MathModelResult,
    ProblemPresentation,
    evaluate_exact_answer,
    evaluate_format_compliance,
    run_math_model,
)


def test_labrat_models_are_explicit_approved_constructors() -> None:
    assert LABRAT_MODELS == {
        "ArithmeticOperation": ArithmeticOperation,
        "ProblemPresentation": ProblemPresentation,
        "MathModelResult": MathModelResult,
    }


def test_labrat_functions_are_explicit_approved_callables() -> None:
    assert LABRAT_FUNCTIONS == {
        "run_math_model": run_math_model,
        "evaluate_exact_answer": evaluate_exact_answer,
        "evaluate_format_compliance": evaluate_format_compliance,
    }


def test_labrat_domain_description_is_human_readable() -> None:
    assert "arithmetic" in LABRAT_DOMAIN_DESCRIPTION.lower()
    assert "presentation" in LABRAT_DOMAIN_DESCRIPTION.lower()
    assert "evaluator" in LABRAT_DOMAIN_DESCRIPTION.lower()
```

- [ ] **Step 2: Run interface tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\toy_math_domain\test_labrat_interface.py -q
```

Expected: FAIL because `LABRAT_MODELS`, `LABRAT_FUNCTIONS`, and `LABRAT_DOMAIN_DESCRIPTION` are not exported yet.

- [ ] **Step 3: Add explicit Labrat exports**

Modify `toy_math_domain/__init__.py` so the existing imports remain and these constants are added after the imports:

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
    "Toy arithmetic domain for testing language models on simple arithmetic. "
    "ArithmeticOperation controls the task, ProblemPresentation controls how "
    "the problem is shown, run_math_model executes the model call, and the "
    "evaluators measure exact-answer accuracy and output-format compliance."
)
```

Add the three new names to `__all__`.

- [ ] **Step 4: Run interface tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\toy_math_domain\test_labrat_interface.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit toy interface**

Run:

```powershell
git add toy_math_domain\__init__.py tests\toy_math_domain\test_labrat_interface.py
git commit -m "feat: expose toy math labrat interface"
```

Expected: commit includes only those two paths.

---

### Task 2: Labrat Manifest Model Contracts

**Files:**
- Create: `labrat_sk/__init__.py`
- Create: `labrat_sk/models.py`
- Create: `tests/labrat_sk/test_models.py`
- Modify: `pyrightconfig.json`

- [ ] **Step 1: Write failing model tests**

Create `tests/labrat_sk/test_models.py`:

```python
from __future__ import annotations

from labrat_sk.models import (
    AnnotationOverlay,
    DomainManifest,
    DomainRuntime,
    FieldManifest,
    FunctionAnnotation,
    FunctionManifest,
    FunctionParameterManifest,
    ModelManifest,
    RawManifest,
    VariableManifest,
)


def test_domain_manifest_preserves_raw_models_functions_and_variables() -> None:
    model = ModelManifest(
        name="ProblemPresentation",
        fields=[
            FieldManifest(
                name="wording",
                type_name="Literal[plain, word_problem]",
                required=True,
            )
        ],
    )
    function = FunctionManifest(
        name="evaluate_exact_answer",
        parameters=[
            FunctionParameterManifest(
                name="result",
                type_name="MathModelResult",
                kind="POSITIONAL_OR_KEYWORD",
                required=True,
            )
        ],
        return_type="list[Observation]",
    )
    function_annotation = FunctionAnnotation(
        function_name="evaluate_exact_answer",
        label="Evaluate exact answer",
        description=(
            "Checks whether the parsed model output equals the expected answer."
        ),
        role_candidates=["evaluator"],
        provenance="human",
    )
    variable = VariableManifest(
        variable_id="presentation.wording",
        label="Presentation wording",
        description=(
            "Controls whether the arithmetic prompt is plain or a word problem."
        ),
        domain_path="ProblemPresentation.wording",
        type_name="Literal[plain, word_problem]",
        role_candidates=["independent", "control"],
        allowed_values=["plain", "word_problem"],
        provenance="human",
    )

    manifest = DomainManifest(
        domain_id="toy_math_domain",
        description="Toy arithmetic domain.",
        models=[model],
        functions=[function],
        function_annotations=[function_annotation],
        variables=[variable],
    )

    assert manifest.domain_id == "toy_math_domain"
    assert manifest.models == [model]
    assert manifest.functions == [function]
    assert manifest.function_annotations == [function_annotation]
    assert manifest.variables == [variable]


def test_annotation_overlay_maps_function_and_variable_annotations() -> None:
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        variables=[
            VariableManifest(
                variable_id="presentation.answer_format",
                label="Answer format",
                description=(
                    "Controls whether the model should answer as an integer or JSON."
                ),
                domain_path="ProblemPresentation.answer_format",
                type_name="Literal[integer_only, json]",
                role_candidates=["independent", "control"],
                allowed_values=["integer_only", "json"],
                provenance="human",
            )
        ],
        functions=[
            FunctionAnnotation(
                function_name="run_math_model",
                label="Run math model",
                description="Calls the selected model with the arithmetic prompt.",
                role_candidates=["runner"],
                provenance="human",
            ),
            FunctionAnnotation(
                function_name="evaluate_exact_answer",
                label="Evaluate exact answer",
                description=(
                    "Checks whether the parsed model output equals the expected answer."
                ),
                role_candidates=["evaluator"],
                provenance="human",
            ),
        ],
    )

    assert overlay.functions[0].role_candidates == ["runner"]
    assert overlay.functions[1].label == "Evaluate exact answer"
    assert overlay.variables[0].role_candidates == ["independent", "control"]
    assert overlay.variables[0].provenance == "human"


def test_domain_runtime_accepts_callable_registries() -> None:
    def sample_function() -> bool:
        return True

    class SampleModel:
        pass

    manifest = DomainManifest(
        domain_id="sample",
        description="Sample domain.",
        models=[],
        functions=[],
        variables=[],
    )

    runtime = DomainRuntime(
        domain_manifest=manifest,
        model_registry={"SampleModel": SampleModel},
        function_registry={"sample_function": sample_function},
    )

    assert runtime.domain_manifest is manifest
    assert runtime.model_registry["SampleModel"] is SampleModel
    assert runtime.function_registry["sample_function"] is sample_function
    assert runtime.statistic_registry == {}


def test_raw_manifest_is_separate_from_annotated_domain_manifest() -> None:
    raw = RawManifest(
        domain_id="toy_math_domain",
        description="Toy arithmetic domain.",
        models=[],
        functions=[],
    )

    assert raw.model_dump(mode="json") == {
        "domain_id": "toy_math_domain",
        "description": "Toy arithmetic domain.",
        "models": [],
        "functions": [],
    }
```

- [ ] **Step 2: Run model tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_models.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'labrat_sk'`.

- [ ] **Step 3: Add package marker**

Create `labrat_sk/__init__.py`:

```python
"""Backend contracts and runtime helpers for Labrat."""
```

- [ ] **Step 4: Add manifest and runtime models**

Create `labrat_sk/models.py`:

```python
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


FunctionRoleCandidate = Literal["runner", "evaluator", "helper"]
VariableRoleCandidate = Literal["independent", "control"]
AnnotationProvenance = Literal["human", "llm", "deterministic"]
ManifestScalar = bool | int | float | str


class FieldManifest(BaseModel):
    name: str
    type_name: str
    required: bool
    default_repr: str | None = None


class ModelManifest(BaseModel):
    name: str
    fields: list[FieldManifest] = Field(default_factory=list)


class FunctionParameterManifest(BaseModel):
    name: str
    type_name: str
    kind: str
    required: bool
    default_repr: str | None = None


class FunctionManifest(BaseModel):
    name: str
    parameters: list[FunctionParameterManifest] = Field(default_factory=list)
    return_type: str


class RawManifest(BaseModel):
    domain_id: str
    description: str
    models: list[ModelManifest] = Field(default_factory=list)
    functions: list[FunctionManifest] = Field(default_factory=list)


class VariableManifest(BaseModel):
    variable_id: str
    label: str
    description: str
    domain_path: str
    type_name: str
    role_candidates: list[VariableRoleCandidate]
    allowed_values: list[ManifestScalar] | None = None
    provenance: AnnotationProvenance = "human"


class FunctionAnnotation(BaseModel):
    function_name: str
    label: str
    description: str
    role_candidates: list[FunctionRoleCandidate]
    provenance: AnnotationProvenance = "human"


class AnnotationOverlay(BaseModel):
    domain_id: str
    variables: list[VariableManifest] = Field(default_factory=list)
    functions: list[FunctionAnnotation] = Field(default_factory=list)


class DomainManifest(BaseModel):
    domain_id: str
    description: str
    models: list[ModelManifest] = Field(default_factory=list)
    functions: list[FunctionManifest] = Field(default_factory=list)
    function_annotations: list[FunctionAnnotation] = Field(default_factory=list)
    variables: list[VariableManifest] = Field(default_factory=list)


class DomainRuntime(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    domain_manifest: DomainManifest
    model_registry: dict[str, type[Any]]
    function_registry: dict[str, Callable[..., Any]]
    statistic_registry: dict[str, Callable[..., Any]] = Field(default_factory=dict)
```

- [ ] **Step 5: Add Labrat packages to project type check**

Modify `pyrightconfig.json` so `include` contains both `labrat_sk` and `labrat_streamlit`:

```json
"include": [
  "char_lab",
  "scripts",
  "tests",
  "char_lab_streamlit",
  "toy_math_domain",
  "labrat_sk",
  "labrat_streamlit"
]
```

Preserve the rest of the file.

- [ ] **Step 6: Run model tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_models.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit model contracts**

Run:

```powershell
git add labrat_sk\__init__.py labrat_sk\models.py tests\labrat_sk\test_models.py pyrightconfig.json
git commit -m "feat: add labrat manifest contracts"
```

Expected: commit includes only those four paths.

---

### Task 3: Raw Manifest Extraction

**Files:**
- Create: `labrat_sk/manifest.py`
- Create: `tests/labrat_sk/test_manifest.py`

- [ ] **Step 1: Write failing raw manifest tests**

Create `tests/labrat_sk/test_manifest.py`:

```python
from __future__ import annotations

import pytest

from labrat_sk.manifest import build_raw_manifest
from toy_math_domain import (
    LABRAT_DOMAIN_DESCRIPTION,
    LABRAT_FUNCTIONS,
    LABRAT_MODELS,
)


def test_build_raw_manifest_extracts_toy_models() -> None:
    raw = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        model_registry=LABRAT_MODELS,
        function_registry=LABRAT_FUNCTIONS,
    )

    model_names = [model.name for model in raw.models]
    assert model_names == [
        "ArithmeticOperation",
        "ProblemPresentation",
        "MathModelResult",
    ]

    operation_fields = {
        field.name: field.type_name
        for field in raw.models[0].fields
    }
    assert operation_fields == {
        "a": "int",
        "b": "int",
        "operation": "Literal[add, subtract, multiply]",
    }

    presentation_fields = {
        field.name: (field.type_name, field.required, field.default_repr)
        for field in raw.models[1].fields
    }
    assert presentation_fields == {
        "wording": ("Literal[plain, word_problem]", True, None),
        "answer_format": ("Literal[integer_only, json]", True, None),
        "include_distractor": ("bool", False, "False"),
    }


def test_build_raw_manifest_extracts_toy_functions() -> None:
    raw = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        model_registry=LABRAT_MODELS,
        function_registry=LABRAT_FUNCTIONS,
    )

    functions = {function.name: function for function in raw.functions}

    run_math_model = functions["run_math_model"]
    assert [parameter.name for parameter in run_math_model.parameters] == [
        "operation",
        "presentation",
        "model",
        "provider",
        "timeout_seconds",
    ]
    assert run_math_model.return_type == "MathModelResult"

    exact = functions["evaluate_exact_answer"]
    assert [parameter.name for parameter in exact.parameters] == ["result"]
    assert exact.parameters[0].type_name == "MathModelResult"
    assert exact.return_type == "list[Observation]"


def test_build_raw_manifest_rejects_non_pydantic_models() -> None:
    class NotPydantic:
        pass

    with pytest.raises(TypeError, match="LABRAT_MODELS entry must be a Pydantic model"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            model_registry={"NotPydantic": NotPydantic},
            function_registry={},
        )


def test_build_raw_manifest_rejects_non_callable_functions() -> None:
    with pytest.raises(TypeError, match="LABRAT_FUNCTIONS entry must be callable"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            model_registry={},
            function_registry={"not_callable": object()},
        )
```

- [ ] **Step 2: Run raw manifest tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_manifest.py -q
```

Expected: FAIL because `labrat_sk.manifest` does not exist.

- [ ] **Step 3: Implement raw manifest extraction**

Create `labrat_sk/manifest.py` with these public functions:

```python
from __future__ import annotations

import inspect
from collections.abc import Callable
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from labrat_sk.models import (
    FieldManifest,
    FunctionManifest,
    FunctionParameterManifest,
    ModelManifest,
    RawManifest,
)
```

Add `_type_name(annotation: Any) -> str`:

```python
def _type_name(annotation: Any) -> str:
    if annotation is inspect.Signature.empty:
        return "Any"
    if annotation is Any:
        return "Any"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return "Literal[" + ", ".join(str(arg) for arg in args) + "]"
    if origin in (Union, UnionType):
        return " | ".join(_type_name(arg) for arg in args)
    if origin in (list, dict, tuple, set):
        inner = ", ".join(_type_name(arg) for arg in args)
        return f"{origin.__name__}[{inner}]"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")
```

Add model extraction:

```python
def _default_repr(value: Any) -> str | None:
    if value is inspect.Signature.empty or value is PydanticUndefined:
        return None
    return repr(value)


def _model_manifest(name: str, model: type[Any]) -> ModelManifest:
    if not isinstance(model, type) or not issubclass(model, BaseModel):
        raise TypeError(f"LABRAT_MODELS entry must be a Pydantic model: {name}")
    fields = [
        FieldManifest(
            name=field_name,
            type_name=_type_name(field.annotation),
            required=field.is_required(),
            default_repr=None if field.is_required() else _default_repr(field.default),
        )
        for field_name, field in model.model_fields.items()
    ]
    return ModelManifest(name=name, fields=fields)
```

Add function extraction:

```python
def _function_manifest(name: str, function: Callable[..., Any]) -> FunctionManifest:
    if not callable(function):
        raise TypeError(f"LABRAT_FUNCTIONS entry must be callable: {name}")
    signature = inspect.signature(function)
    parameters = [
        FunctionParameterManifest(
            name=parameter.name,
            type_name=_type_name(parameter.annotation),
            kind=parameter.kind.name,
            required=parameter.default is inspect.Signature.empty,
            default_repr=_default_repr(parameter.default),
        )
        for parameter in signature.parameters.values()
    ]
    return FunctionManifest(
        name=name,
        parameters=parameters,
        return_type=_type_name(signature.return_annotation),
    )
```

Add the public builder:

```python
def build_raw_manifest(
    *,
    domain_id: str,
    description: str,
    model_registry: dict[str, type[Any]],
    function_registry: dict[str, Callable[..., Any]],
) -> RawManifest:
    return RawManifest(
        domain_id=domain_id,
        description=description,
        models=[
            _model_manifest(name, model)
            for name, model in model_registry.items()
        ],
        functions=[
            _function_manifest(name, function)
            for name, function in function_registry.items()
        ],
    )
```

Leave overlay merge for Task 4.

- [ ] **Step 4: Run raw manifest tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_manifest.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit raw manifest extraction**

Run:

```powershell
git add labrat_sk\manifest.py tests\labrat_sk\test_manifest.py
git commit -m "feat: extract labrat raw manifests"
```

Expected: commit includes only those two paths.

---

### Task 4: Toy Annotation Overlay And DomainRuntime Loader

**Files:**
- Modify: `labrat_sk/manifest.py`
- Create: `labrat_sk/domain.py`
- Modify: `tests/labrat_sk/test_manifest.py`
- Create: `tests/labrat_sk/test_domain.py`

- [ ] **Step 1: Add failing overlay tests**

Add these imports near the top of `tests/labrat_sk/test_manifest.py`, beside the existing imports:

```python
from labrat_sk.domain import toy_math_annotation_overlay
from labrat_sk.manifest import apply_annotation_overlay
from labrat_sk.models import FunctionAnnotation
```

Append these tests:

```python
def test_apply_annotation_overlay_adds_variables_and_function_annotations() -> None:
    raw = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        model_registry=LABRAT_MODELS,
        function_registry=LABRAT_FUNCTIONS,
    )

    manifest = apply_annotation_overlay(raw, toy_math_annotation_overlay())

    function_annotations = {
        annotation.function_name: annotation
        for annotation in manifest.function_annotations
    }
    assert function_annotations["run_math_model"].label == "Run math model"
    assert function_annotations["run_math_model"].role_candidates == ["runner"]
    assert function_annotations["run_math_model"].provenance == "human"
    assert function_annotations["evaluate_exact_answer"].role_candidates == [
        "evaluator"
    ]
    assert function_annotations["evaluate_format_compliance"].role_candidates == [
        "evaluator"
    ]

    variables = {variable.variable_id: variable for variable in manifest.variables}
    assert (
        variables["presentation.wording"].domain_path
        == "ProblemPresentation.wording"
    )
    assert variables["presentation.wording"].role_candidates == [
        "independent",
        "control",
    ]
    assert variables["presentation.wording"].allowed_values == [
        "plain",
        "word_problem",
    ]
    assert variables["presentation.answer_format"].allowed_values == [
        "integer_only",
        "json",
    ]
    assert variables["presentation.include_distractor"].allowed_values == [
        False,
        True,
    ]
    assert variables["operation.operation"].role_candidates == ["control"]
    assert variables["runner.model"].allowed_values is None


def test_apply_annotation_overlay_rejects_domain_mismatch() -> None:
    raw = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        model_registry=LABRAT_MODELS,
        function_registry=LABRAT_FUNCTIONS,
    )
    overlay = toy_math_annotation_overlay().model_copy(update={"domain_id": "other"})

    with pytest.raises(ValueError, match="overlay domain_id other does not match"):
        apply_annotation_overlay(raw, overlay)


def test_apply_annotation_overlay_rejects_unknown_function_annotation() -> None:
    raw = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        model_registry=LABRAT_MODELS,
        function_registry=LABRAT_FUNCTIONS,
    )
    overlay = toy_math_annotation_overlay().model_copy(
        update={
            "functions": [
                FunctionAnnotation(
                    function_name="missing",
                    label="Missing",
                    description="Missing function.",
                    role_candidates=["runner"],
                    provenance="human",
                )
            ]
        }
    )

    with pytest.raises(ValueError, match="overlay references unknown functions: missing"):
        apply_annotation_overlay(raw, overlay)
```

- [ ] **Step 2: Write failing runtime loader tests**

Create `tests/labrat_sk/test_domain.py`:

```python
from __future__ import annotations

from labrat_sk.domain import load_toy_math_domain_runtime
from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    ProblemPresentation,
    evaluate_exact_answer,
    evaluate_format_compliance,
    run_math_model,
)


def test_load_toy_math_domain_runtime_builds_ready_runtime() -> None:
    runtime = load_toy_math_domain_runtime()

    assert runtime.domain_manifest.domain_id == "toy_math_domain"
    assert [model.name for model in runtime.domain_manifest.models] == [
        "ArithmeticOperation",
        "ProblemPresentation",
        "MathModelResult",
    ]
    assert runtime.model_registry == {
        "ArithmeticOperation": ArithmeticOperation,
        "ProblemPresentation": ProblemPresentation,
        "MathModelResult": MathModelResult,
    }
    assert runtime.function_registry == {
        "run_math_model": run_math_model,
        "evaluate_exact_answer": evaluate_exact_answer,
        "evaluate_format_compliance": evaluate_format_compliance,
    }
    assert runtime.statistic_registry == {}


def test_load_toy_math_domain_runtime_does_not_execute_domain_functions(
    monkeypatch,
) -> None:
    import toy_math_domain

    def fail_if_called(*args, **kwargs):
        raise AssertionError("run_math_model should not be called while loading")

    monkeypatch.setitem(
        toy_math_domain.LABRAT_FUNCTIONS,
        "run_math_model",
        fail_if_called,
    )

    runtime = load_toy_math_domain_runtime()

    assert runtime.function_registry["run_math_model"] is fail_if_called
```

- [ ] **Step 3: Run overlay and runtime tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_manifest.py tests\labrat_sk\test_domain.py -q
```

Expected: FAIL because `toy_math_annotation_overlay`, `apply_annotation_overlay`, and `labrat_sk.domain` do not exist yet.

- [ ] **Step 4: Implement overlay merge**

Add these imports to `labrat_sk/manifest.py`:

```python
from labrat_sk.models import AnnotationOverlay, DomainManifest, VariableManifest
```

Add these helpers and public function:

```python
def _known_domain_path_prefixes(raw: RawManifest) -> set[str]:
    return {
        *(model.name for model in raw.models),
        *(function.name for function in raw.functions),
    }


def _validate_overlay(raw: RawManifest, overlay: AnnotationOverlay) -> None:
    if overlay.domain_id != raw.domain_id:
        raise ValueError(
            f"overlay domain_id {overlay.domain_id} does not match {raw.domain_id}"
        )
    function_names = {function.name for function in raw.functions}
    annotated_function_names = {
        annotation.function_name
        for annotation in overlay.functions
    }
    unknown_functions = sorted(annotated_function_names - function_names)
    if unknown_functions:
        names = ", ".join(unknown_functions)
        raise ValueError(f"overlay references unknown functions: {names}")
    source_prefixes = _known_domain_path_prefixes(raw)
    for variable in overlay.variables:
        prefix = variable.domain_path.split(".", maxsplit=1)[0]
        if prefix not in source_prefixes:
            raise ValueError(
                f"overlay variable {variable.variable_id} uses unknown domain_path "
                f"{variable.domain_path}"
            )


def apply_annotation_overlay(
    raw: RawManifest,
    overlay: AnnotationOverlay,
) -> DomainManifest:
    _validate_overlay(raw, overlay)
    variables: list[VariableManifest] = list(overlay.variables)
    return DomainManifest(
        domain_id=raw.domain_id,
        description=raw.description,
        models=raw.models,
        functions=raw.functions,
        function_annotations=list(overlay.functions),
        variables=variables,
    )
```

- [ ] **Step 5: Implement hardwired toy runtime loader**

Create `labrat_sk/domain.py`:

```python
from __future__ import annotations

from labrat_sk.manifest import apply_annotation_overlay, build_raw_manifest
from labrat_sk.models import (
    AnnotationOverlay,
    DomainRuntime,
    FunctionAnnotation,
    VariableManifest,
)


def toy_math_annotation_overlay() -> AnnotationOverlay:
    return AnnotationOverlay(
        domain_id="toy_math_domain",
        variables=[
            VariableManifest(
                variable_id="presentation.wording",
                label="Presentation wording",
                description=(
                    "Controls whether the arithmetic prompt is direct or written "
                    "as a word problem."
                ),
                domain_path="ProblemPresentation.wording",
                type_name="Literal[plain, word_problem]",
                role_candidates=["independent", "control"],
                allowed_values=["plain", "word_problem"],
                provenance="human",
            ),
            VariableManifest(
                variable_id="presentation.answer_format",
                label="Answer format",
                description=(
                    "Controls whether the answer must be an integer or JSON."
                ),
                domain_path="ProblemPresentation.answer_format",
                type_name="Literal[integer_only, json]",
                role_candidates=["independent", "control"],
                allowed_values=["integer_only", "json"],
                provenance="human",
            ),
            VariableManifest(
                variable_id="presentation.include_distractor",
                label="Distractor text",
                description=(
                    "Controls whether the prompt includes irrelevant distractor text."
                ),
                domain_path="ProblemPresentation.include_distractor",
                type_name="bool",
                role_candidates=["independent", "control"],
                allowed_values=[False, True],
                provenance="human",
            ),
            VariableManifest(
                variable_id="operation.operation",
                label="Arithmetic operation",
                description=(
                    "Controls whether the arithmetic task is addition, "
                    "subtraction, or multiplication."
                ),
                domain_path="ArithmeticOperation.operation",
                type_name="Literal[add, subtract, multiply]",
                role_candidates=["control"],
                allowed_values=["add", "subtract", "multiply"],
                provenance="human",
            ),
            VariableManifest(
                variable_id="runner.model",
                label="Model name",
                description="Names the model passed to the runner.",
                domain_path="run_math_model.model",
                type_name="str",
                role_candidates=["control"],
                allowed_values=None,
                provenance="human",
            ),
            VariableManifest(
                variable_id="runner.provider",
                label="Model provider",
                description=(
                    "Controls which configured model provider executes the call."
                ),
                domain_path="run_math_model.provider",
                type_name="Literal[ollama, openrouter]",
                role_candidates=["control"],
                allowed_values=["ollama", "openrouter"],
                provenance="human",
            ),
            VariableManifest(
                variable_id="runner.timeout_seconds",
                label="Timeout seconds",
                description="Controls the maximum runner call duration.",
                domain_path="run_math_model.timeout_seconds",
                type_name="float",
                role_candidates=["control"],
                allowed_values=None,
                provenance="human",
            ),
        ],
        functions=[
            FunctionAnnotation(
                function_name="run_math_model",
                label="Run math model",
                description=(
                    "Calls the selected model with an arithmetic problem prompt."
                ),
                role_candidates=["runner"],
                provenance="human",
            ),
            FunctionAnnotation(
                function_name="evaluate_exact_answer",
                label="Evaluate exact answer",
                description=(
                    "Checks whether the parsed model output equals the expected answer."
                ),
                role_candidates=["evaluator"],
                provenance="human",
            ),
            FunctionAnnotation(
                function_name="evaluate_format_compliance",
                label="Evaluate format compliance",
                description=(
                    "Checks whether the model output satisfies the requested "
                    "answer format."
                ),
                role_candidates=["evaluator"],
                provenance="human",
            ),
        ],
    )


def load_toy_math_domain_runtime() -> DomainRuntime:
    import toy_math_domain

    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=toy_math_domain.LABRAT_DOMAIN_DESCRIPTION,
        model_registry=toy_math_domain.LABRAT_MODELS,
        function_registry=toy_math_domain.LABRAT_FUNCTIONS,
    )
    domain_manifest = apply_annotation_overlay(
        raw_manifest,
        toy_math_annotation_overlay(),
    )
    return DomainRuntime(
        domain_manifest=domain_manifest,
        model_registry=toy_math_domain.LABRAT_MODELS,
        function_registry=toy_math_domain.LABRAT_FUNCTIONS,
    )
```

- [ ] **Step 6: Run overlay and runtime tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk\test_manifest.py tests\labrat_sk\test_domain.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit overlay and loader**

Run:

```powershell
git add labrat_sk\manifest.py labrat_sk\domain.py tests\labrat_sk\test_manifest.py tests\labrat_sk\test_domain.py
git commit -m "feat: load toy math labrat domain runtime"
```

Expected: commit includes only those four paths.

---

### Task 5: Streamlit Domain Status Integration

**Files:**
- Modify: `labrat_streamlit/state.py`
- Modify: `labrat_streamlit/app.py`
- Modify: `tests/labrat_streamlit/test_state.py`
- Modify: `tests/labrat_streamlit/test_app.py`

- [ ] **Step 1: Add failing state test for manifest storage**

In `tests/labrat_streamlit/test_state.py`, update `test_initialize_state_sets_shell_defaults` with:

```python
assert session_state[state.DOMAIN_MANIFEST_KEY] == {}
```

Expected failure before implementation: `AttributeError` for `DOMAIN_MANIFEST_KEY`.

- [ ] **Step 2: Add failing app tests for runtime connection**

In `tests/labrat_streamlit/test_app.py`, add:

```python
from typing import Any, cast

from labrat_sk.models import DomainRuntime
```

Append these tests:

```python
class _ManifestStub:
    def model_dump(self, *, mode: str) -> dict[str, Any]:
        assert mode == "json"
        return {
            "domain_id": "toy_math_domain",
            "models": [{"name": "ArithmeticOperation"}],
            "functions": [{"name": "run_math_model"}],
            "variables": [{"variable_id": "presentation.wording"}],
        }


class _RuntimeStub:
    domain_manifest = _ManifestStub()


def test_connect_domain_runtime_marks_domain_ready() -> None:
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state)

    app._connect_domain_runtime(
        session_state,
        loader=lambda: cast(DomainRuntime, _RuntimeStub()),
    )

    assert session_state[state.DOMAIN_STATUS_KEY] == "ready"
    assert session_state[state.LAST_ERROR_KEY] == ""
    assert session_state[state.DOMAIN_MANIFEST_KEY] == {
        "domain_id": "toy_math_domain",
        "models": [{"name": "ArithmeticOperation"}],
        "functions": [{"name": "run_math_model"}],
        "variables": [{"variable_id": "presentation.wording"}],
    }


def test_connect_domain_runtime_records_loader_error() -> None:
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state)

    def fail() -> _RuntimeStub:
        raise RuntimeError("domain unavailable")

    app._connect_domain_runtime(session_state, loader=fail)

    assert session_state[state.DOMAIN_STATUS_KEY] == "error"
    assert session_state[state.LAST_ERROR_KEY] == "domain unavailable"
    assert session_state[state.DOMAIN_MANIFEST_KEY] == {}
```

- [ ] **Step 3: Run Streamlit tests to verify they fail**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_streamlit\test_state.py tests\labrat_streamlit\test_app.py -q
```

Expected: FAIL because `DOMAIN_MANIFEST_KEY` and `_connect_domain_runtime` do not exist.

- [ ] **Step 4: Add manifest state key**

Modify `labrat_streamlit/state.py`:

```python
DOMAIN_MANIFEST_KEY = "labrat_domain_manifest"
```

In `initialize_state`, add:

```python
session_state.setdefault(DOMAIN_MANIFEST_KEY, {})
```

- [ ] **Step 5: Connect the app to the runtime loader**

Modify imports in `labrat_streamlit/app.py`:

```python
from collections.abc import Callable
```

already exists. Add:

```python
from labrat_sk.domain import load_toy_math_domain_runtime  # noqa: E402
from labrat_sk.models import DomainRuntime  # noqa: E402
```

After `state.initialize_state(session_state)` in `main()`, call:

```python
_connect_domain_runtime(session_state)
```

Add this helper:

```python
def _connect_domain_runtime(
    session_state: dict[str, Any],
    *,
    loader: Callable[[], DomainRuntime] = load_toy_math_domain_runtime,
) -> None:
    if session_state.get(state.DOMAIN_STATUS_KEY) == "ready":
        return
    try:
        runtime = loader()
    except Exception as exc:
        session_state[state.DOMAIN_STATUS_KEY] = "error"
        session_state[state.LAST_ERROR_KEY] = str(exc)
        session_state[state.DOMAIN_MANIFEST_KEY] = {}
        return
    session_state[state.DOMAIN_STATUS_KEY] = "ready"
    session_state[state.LAST_ERROR_KEY] = ""
    session_state[state.DOMAIN_MANIFEST_KEY] = runtime.domain_manifest.model_dump(
        mode="json"
    )
```

- [ ] **Step 6: Render ready/error domain setup**

Replace `_render_domain_setup()` in `labrat_streamlit/app.py` with:

```python
def _render_domain_setup(session_state: dict[str, Any]) -> None:
    st.subheader("Domain setup")
    domain_status = str(session_state.get(state.DOMAIN_STATUS_KEY, "not connected"))
    if domain_status == "ready":
        st.success("Hardwired toy_math_domain active.")
    elif domain_status == "error":
        st.error(str(session_state.get(state.LAST_ERROR_KEY, "Domain load failed.")))
    else:
        st.info("Hardwired toy_math_domain will be connected in this stage.")
    st.caption("Future: manifest upload and external domain loading.")
    manifest = session_state.get(state.DOMAIN_MANIFEST_KEY, {})
    if isinstance(manifest, dict) and manifest:
        st.json(manifest, expanded=False)
```

Update the call in `main()`:

```python
_render_domain_setup(session_state)
```

- [ ] **Step 7: Run Streamlit tests to verify they pass**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_streamlit\test_state.py tests\labrat_streamlit\test_app.py -q
```

Expected: PASS.

- [ ] **Step 8: Run focused Streamlit smoke check**

Run:

```powershell
@'
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path("labrat_streamlit/app.py")), default_timeout=15)
app.run()
assert not app.exception, app.exception
assert ("Domain", "ready") in [(metric.label, metric.value) for metric in app.metric]
assert "Hardwired toy_math_domain active." in [item.value for item in app.success]
print("domain runtime streamlit smoke passed")
'@ | .venv\Scripts\python -
```

Expected: `domain runtime streamlit smoke passed`.

- [ ] **Step 9: Commit Streamlit domain status integration**

Run:

```powershell
git add labrat_streamlit\state.py labrat_streamlit\app.py tests\labrat_streamlit\test_state.py tests\labrat_streamlit\test_app.py
git commit -m "feat: show labrat domain runtime in streamlit"
```

Expected: commit includes only those four paths.

---

### Task 6: Final Stage 2 Verification

**Files:**
- Modify only files from Tasks 1-5 if verification finds issues.

- [ ] **Step 1: Run Stage 2 tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\labrat_sk tests\toy_math_domain\test_labrat_interface.py tests\labrat_streamlit -q
```

Expected: PASS.

- [ ] **Step 2: Run existing toy and Streamlit tests**

Run:

```powershell
.venv\Scripts\python -m pytest tests\toy_math_domain tests\streamlit -q
```

Expected: PASS.

- [ ] **Step 3: Run formatting for touched code**

Run:

```powershell
.venv\Scripts\python -m ruff format labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain\test_labrat_interface.py toy_math_domain\__init__.py
```

Expected: command completes. If formatting changes files, inspect with:

```powershell
git diff -- labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain\test_labrat_interface.py toy_math_domain\__init__.py
```

- [ ] **Step 4: Run lint for touched code**

Run:

```powershell
.venv\Scripts\python -m ruff check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain\test_labrat_interface.py toy_math_domain\__init__.py
```

Expected: PASS.

- [ ] **Step 5: Run project type check**

Run:

```powershell
.venv\Scripts\python -m pyright
```

Expected: PASS. If unrelated existing errors appear outside `labrat_sk`, `labrat_streamlit`, `toy_math_domain`, or their tests, record them and do not change unrelated files.

- [ ] **Step 6: Confirm out-of-scope modules were not created**

Run:

```powershell
Test-Path labrat_sk\graph.py
Test-Path labrat_sk\planner.py
Test-Path labrat_sk\script_runner.py
Test-Path labrat_sk\statistics.py
```

Expected:

```text
False
False
False
False
```

- [ ] **Step 7: Commit verification fixes if needed**

If Steps 1-6 required fixes, run:

```powershell
git add labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain\test_labrat_interface.py toy_math_domain\__init__.py pyrightconfig.json
git commit -m "fix: verify labrat domain runtime"
```

If no files changed, skip this commit.

---

## Stage 2 Review Checkpoint

Stop after Stage 2. The user should review:

- `toy_math_domain/__init__.py`
- `labrat_sk/models.py`
- `labrat_sk/manifest.py`
- `labrat_sk/domain.py`
- `labrat_streamlit/app.py`
- `labrat_streamlit/state.py`
- `tests/labrat_sk/`
- `tests/toy_math_domain/test_labrat_interface.py`
- relevant `tests/labrat_streamlit/` changes

Do not proceed to Stage 3 Planner graph work until the user approves the manifest shape and runtime boundary.
