# Function Parameter Annotations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add human-authored annotations for function arguments, validate them against real function signatures, and expose them in the domain manifest.

**Architecture:** Keep deterministic function signature introspection in `FunctionParameterManifest` unchanged. Add `FunctionParameterAnnotation` as an overlay model, store overlay entries on `AnnotationOverlay`, validate each entry against `RawManifest.functions[].parameters[]`, and expose valid annotations on `DomainManifest` beside existing `function_annotations`.

**Tech Stack:** Python, Pydantic models, pytest, existing Labrat manifest builder.

---

## File Structure

- Modify `labrat_sk/models.py`
  - Add `FunctionParameterAnnotation`.
  - Add `function_parameters` to `AnnotationOverlay`.
  - Add `function_parameter_annotations` to `DomainManifest`.
- Modify `labrat_sk/manifest.py`
  - Copy validated parameter annotations from overlay to `DomainManifest`.
  - Validate that every parameter annotation references a real function and real parameter.
- Modify `labrat_sk/domain.py`
  - Add toy math parameter annotations for public domain functions.
- Modify `prompts/labrat_planner_stage3.md`
  - Clarify that function-parameter annotations are part of the domain manifest and should guide argument choices.
- Modify `tests/labrat_sk/test_models.py`
  - Cover the new Pydantic models and manifest fields.
- Modify `tests/labrat_sk/test_manifest.py`
  - Cover overlay propagation and validation errors.
- Modify `tests/labrat_sk/test_domain.py`
  - Cover toy math runtime parameter annotations.
- Modify `tests/labrat_sk/test_planner.py`
  - Cover the planner prompt wording.

---

### Task 1: Add Model Fields

**Files:**
- Modify: `labrat_sk/models.py`
- Test: `tests/labrat_sk/test_models.py`

- [ ] **Step 1: Write the failing model tests**

Update the import list in `tests/labrat_sk/test_models.py`:

```python
from labrat_sk.models import (
    AnnotationOverlay,
    DomainManifest,
    DomainRuntime,
    FieldManifest,
    FunctionAnnotation,
    FunctionManifest,
    FunctionParameterAnnotation,
    FunctionParameterManifest,
    ModelManifest,
    RawManifest,
    VariableManifest,
)
```

In `test_domain_manifest_preserves_raw_models_functions_and_variables`, create and assert a parameter annotation:

```python
    parameter_annotation = FunctionParameterAnnotation(
        function_name="evaluate_exact_answer",
        parameter_name="result",
        label="Model result",
        description="Completed runner output passed to the evaluator.",
        provenance="human",
    )
```

Pass it into `DomainManifest`:

```python
    manifest = DomainManifest(
        domain_id="toy_math_domain",
        description="Toy arithmetic domain.",
        models=[model],
        functions=[function],
        function_annotations=[function_annotation],
        function_parameter_annotations=[parameter_annotation],
        variables=[variable],
    )
```

Add this assertion:

```python
    assert manifest.function_parameter_annotations == [parameter_annotation]
```

In `test_annotation_overlay_maps_function_and_variable_annotations`, pass a parameter annotation into `AnnotationOverlay`:

```python
        function_parameters=[
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="provider",
                label="Model provider",
                description="Selects the backend provider used for the model call.",
                allowed_values=["ollama", "openrouter"],
                provenance="human",
            )
        ],
```

Add these assertions:

```python
    assert overlay.function_parameters[0].function_name == "run_math_model"
    assert overlay.function_parameters[0].parameter_name == "provider"
    assert overlay.function_parameters[0].allowed_values == ["ollama", "openrouter"]
```

- [ ] **Step 2: Run the model tests and verify failure**

Run:

```powershell
pytest tests\labrat_sk\test_models.py -q
```

Expected: failure because `FunctionParameterAnnotation`, `AnnotationOverlay.function_parameters`, and `DomainManifest.function_parameter_annotations` do not exist.

- [ ] **Step 3: Implement the model changes**

Add this model after `FunctionAnnotation` in `labrat_sk/models.py`:

```python
class FunctionParameterAnnotation(BaseModel):
    function_name: str
    parameter_name: str
    label: str
    description: str
    allowed_values: list[ManifestScalar] | None = None
    provenance: AnnotationProvenance = "human"
```

Update `AnnotationOverlay`:

```python
class AnnotationOverlay(BaseModel):
    domain_id: str
    variables: list[VariableManifest] = Field(default_factory=list)
    functions: list[FunctionAnnotation] = Field(default_factory=list)
    function_parameters: list[FunctionParameterAnnotation] = Field(
        default_factory=list
    )
```

Update `DomainManifest`:

```python
class DomainManifest(BaseModel):
    domain_id: str
    description: str
    models: list[ModelManifest] = Field(default_factory=list)
    functions: list[FunctionManifest] = Field(default_factory=list)
    function_annotations: list[FunctionAnnotation] = Field(default_factory=list)
    function_parameter_annotations: list[FunctionParameterAnnotation] = Field(
        default_factory=list
    )
    variables: list[VariableManifest] = Field(default_factory=list)
```

- [ ] **Step 4: Run the model tests and verify pass**

Run:

```powershell
pytest tests\labrat_sk\test_models.py -q
```

Expected: all tests in `tests/labrat_sk/test_models.py` pass.

---

### Task 2: Validate and Expose Overlay Entries

**Files:**
- Modify: `labrat_sk/manifest.py`
- Test: `tests/labrat_sk/test_manifest.py`

- [ ] **Step 1: Write failing manifest tests**

Update imports in `tests/labrat_sk/test_manifest.py`:

```python
from labrat_sk.models import (
    AnnotationOverlay,
    FunctionAnnotation,
    FunctionParameterAnnotation,
    VariableManifest,
)
```

In `test_apply_annotation_overlay_merges_overlay_with_raw_manifest`, assert that parameter annotations are propagated:

```python
    provider = next(
        annotation
        for annotation in manifest.function_parameter_annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "provider"
    )
    assert provider.label == "Model provider"
    assert provider.allowed_values == ["ollama", "openrouter"]
```

Add this test for unknown functions:

```python
def test_apply_annotation_overlay_rejects_unknown_function_parameter_function() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        function_parameters=[
            FunctionParameterAnnotation(
                function_name="missing_function",
                parameter_name="provider",
                label="Provider",
                description="Invalid function.",
            )
        ],
    )

    with pytest.raises(ValueError, match="missing_function"):
        apply_annotation_overlay(raw_manifest, overlay)
```

Add this test for unknown parameters:

```python
def test_apply_annotation_overlay_rejects_unknown_function_parameter_name() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        function_parameters=[
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="missing_parameter",
                label="Missing parameter",
                description="Invalid parameter.",
            )
        ],
    )

    with pytest.raises(ValueError, match="run_math_model.missing_parameter"):
        apply_annotation_overlay(raw_manifest, overlay)
```

- [ ] **Step 2: Run manifest tests and verify failure**

Run:

```powershell
pytest tests\labrat_sk\test_manifest.py -q
```

Expected: failure because the overlay is not propagated or validated yet.

- [ ] **Step 3: Implement overlay propagation**

Update `apply_annotation_overlay` in `labrat_sk/manifest.py`:

```python
def apply_annotation_overlay(
    raw_manifest: RawManifest,
    overlay: AnnotationOverlay,
) -> DomainManifest:
    _validate_overlay(raw_manifest, overlay)
    return DomainManifest(
        domain_id=raw_manifest.domain_id,
        description=raw_manifest.description,
        models=raw_manifest.models,
        functions=raw_manifest.functions,
        function_annotations=overlay.functions,
        function_parameter_annotations=overlay.function_parameters,
        variables=overlay.variables,
    )
```

- [ ] **Step 4: Implement function-parameter validation**

Add this helper near `_known_domain_paths` in `labrat_sk/manifest.py`:

```python
def _known_function_parameters(raw_manifest: RawManifest) -> dict[str, set[str]]:
    return {
        function.name: {parameter.name for parameter in function.parameters}
        for function in raw_manifest.functions
    }
```

Add this validation block inside `_validate_overlay`, after function annotation validation:

```python
    function_parameters = _known_function_parameters(raw_manifest)
    for annotation in overlay.function_parameters:
        parameter_names = function_parameters.get(annotation.function_name)
        if parameter_names is None:
            raise ValueError(
                "Annotation overlay references unknown function "
                f"{annotation.function_name!r}"
            )
        if annotation.parameter_name not in parameter_names:
            raise ValueError(
                "Annotation overlay references unknown function parameter "
                f"{annotation.function_name}.{annotation.parameter_name!r}"
            )
```

During implementation, format the second message as a normal dotted name:

```python
f"{annotation.function_name}.{annotation.parameter_name}"
```

The final message should contain `run_math_model.missing_parameter` so the test can match it.

- [ ] **Step 5: Run manifest tests and verify pass**

Run:

```powershell
pytest tests\labrat_sk\test_manifest.py -q
```

Expected: all tests in `tests/labrat_sk/test_manifest.py` pass.

---

### Task 3: Add Toy Math Parameter Annotations

**Files:**
- Modify: `labrat_sk/domain.py`
- Test: `tests/labrat_sk/test_domain.py`

- [ ] **Step 1: Write failing domain test**

Add these assertions to `test_load_toy_math_domain_runtime_returns_manifest_and_registries` in `tests/labrat_sk/test_domain.py`:

```python
    annotations = runtime.domain_manifest.function_parameter_annotations
    assert annotations
    annotated_parameters = {
        (annotation.function_name, annotation.parameter_name)
        for annotation in annotations
    }
    assert annotated_parameters == {
        ("run_math_model", "operation"),
        ("run_math_model", "presentation"),
        ("run_math_model", "model"),
        ("run_math_model", "provider"),
        ("run_math_model", "timeout_seconds"),
        ("evaluate_exact_answer", "result"),
        ("evaluate_format_compliance", "result"),
    }
    provider = next(
        annotation
        for annotation in annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "provider"
    )
    assert provider.allowed_values == ["ollama", "openrouter"]
```

- [ ] **Step 2: Run domain test and verify failure**

Run:

```powershell
pytest tests\labrat_sk\test_domain.py -q
```

Expected: failure because toy math parameter annotations are not populated.

- [ ] **Step 3: Add parameter annotations to toy math overlay**

Update imports in `labrat_sk/domain.py`:

```python
from labrat_sk.models import (
    AnnotationOverlay,
    DomainRuntime,
    FunctionAnnotation,
    FunctionParameterAnnotation,
    VariableManifest,
)
```

Add `function_parameters=[...]` to the `AnnotationOverlay(...)` returned by `toy_math_annotation_overlay()`:

```python
        function_parameters=[
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="operation",
                label="Arithmetic operation input",
                description="Structured arithmetic task passed to the runner.",
            ),
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="presentation",
                label="Problem presentation input",
                description="Structured prompt presentation settings passed to the runner.",
            ),
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="model",
                label="Model name",
                description="Model identifier passed to the selected provider.",
            ),
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="provider",
                label="Model provider",
                description="Backend provider used for the model call.",
                allowed_values=["ollama", "openrouter"],
            ),
            FunctionParameterAnnotation(
                function_name="run_math_model",
                parameter_name="timeout_seconds",
                label="Runner timeout seconds",
                description="Maximum seconds allowed for one model call.",
            ),
            FunctionParameterAnnotation(
                function_name="evaluate_exact_answer",
                parameter_name="result",
                label="Model result",
                description="Completed runner output checked for exact-answer correctness.",
            ),
            FunctionParameterAnnotation(
                function_name="evaluate_format_compliance",
                parameter_name="result",
                label="Model result",
                description="Completed runner output checked for answer-format compliance.",
            ),
        ],
```

- [ ] **Step 4: Run domain test and verify pass**

Run:

```powershell
pytest tests\labrat_sk\test_domain.py -q
```

Expected: all tests in `tests/labrat_sk/test_domain.py` pass.

---

### Task 4: Teach the Planner Prompt About Parameter Annotations

**Files:**
- Modify: `prompts/labrat_planner_stage3.md`
- Test: `tests/labrat_sk/test_planner.py`

- [ ] **Step 1: Write failing prompt test**

Add this test to `tests/labrat_sk/test_planner.py`:

```python
def test_default_rendered_prompt_mentions_function_parameter_annotations() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json="{}",
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="",
            latest_user_message_or_command="design an experiment",
            latest_tool_results_json="[]",
        )
    )

    assert "function-parameter annotations" in prompt
    assert "argument choices" in prompt
```

- [ ] **Step 2: Run prompt test and verify failure**

Run:

```powershell
pytest tests\labrat_sk\test_planner.py::test_default_rendered_prompt_mentions_function_parameter_annotations -q
```

Expected: failure because the prompt does not mention function-parameter annotations yet.

- [ ] **Step 3: Update prompt wording**

In `prompts/labrat_planner_stage3.md`, update the `read_domain` result expectation from:

```markdown
- function signatures and annotations when relevant.
```

to:

```markdown
- function signatures, function annotations, and function-parameter annotations
  when relevant.
```

Add this bullet under `Experiment Design Guidance`, after reading the domain:

```markdown
- Use function-parameter annotations to understand runner and evaluator
  argument choices, especially scalar controls such as provider, model, and
  timeout values.
```

- [ ] **Step 4: Run prompt test and verify pass**

Run:

```powershell
pytest tests\labrat_sk\test_planner.py::test_default_rendered_prompt_mentions_function_parameter_annotations -q
```

Expected: the new prompt test passes.

---

### Task 5: Focused and Full Verification

**Files:**
- Verify only.

- [ ] **Step 1: Run focused Labrat tests**

Run:

```powershell
pytest tests\labrat_sk\test_models.py tests\labrat_sk\test_manifest.py tests\labrat_sk\test_domain.py tests\labrat_sk\test_planner.py -q
```

Expected: all focused tests pass.

- [ ] **Step 2: Run broader Labrat tests**

Run:

```powershell
pytest tests\labrat_sk -q
```

Expected: all Labrat tests pass.

- [ ] **Step 3: Run repository verification**

Run:

```powershell
pytest -q
ruff check .
pyright
git diff --check
```

Expected:

- `pytest -q` passes.
- `ruff check .` reports all checks passed.
- `pyright` reports 0 errors.
- `git diff --check` reports no whitespace errors.

---

## Self-Review

**Spec coverage:**

- Adds `FunctionParameterAnnotation` with the requested fields.
- Adds it to `AnnotationOverlay`.
- Exposes validated annotations on `DomainManifest`.
- Cross-checks annotations against real function names and parameter names in `_validate_overlay`.
- Keeps `FunctionParameterManifest` as the deterministic signature manifest.
- Adds toy math annotations so the feature is visible in real domain output.
- Adds prompt guidance so the planner knows the new manifest section matters.

**Placeholder scan:**

- No placeholder implementation steps.
- No deferred validation.
- No undefined types in code snippets.

**Type consistency:**

- Overlay field name is `function_parameters`.
- Domain manifest field name is `function_parameter_annotations`.
- Annotation key fields are `function_name` and `parameter_name`.
- Validation uses `RawManifest.functions[].parameters[]`, which already contains `FunctionParameterManifest` entries.
