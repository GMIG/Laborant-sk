from __future__ import annotations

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
        return_type="bool",
    )
    function_annotation = FunctionAnnotation(
        function_name="evaluate_exact_answer",
        label="Evaluate exact answer",
        description="Checks whether the parsed model output equals the expected answer.",
        role_candidates=["evaluator"],
        provenance="human",
    )
    parameter_annotation = FunctionParameterAnnotation(
        name="result",
        function_name="evaluate_exact_answer",
        parameter_name="result",
        label="Model result",
        description="Completed runner output passed to the evaluator.",
        type_name="MathModelResult",
        role_candidates=[],
        provenance="human",
    )
    variable = VariableManifest(
        name="presentation.wording",
        label="Presentation wording",
        description="Controls whether the arithmetic prompt is plain or a word problem.",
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
        function_parameter_annotations=[parameter_annotation],
        variables=[variable],
    )

    assert manifest.domain_id == "toy_math_domain"
    assert manifest.models == [model]
    assert manifest.functions == [function]
    assert manifest.function_annotations == [function_annotation]
    assert manifest.function_parameter_annotations == [parameter_annotation]
    assert manifest.variables == [variable]


def test_annotation_overlay_maps_function_and_variable_annotations() -> None:
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        variables=[
            VariableManifest(
                name="presentation.answer_format",
                label="Answer format",
                description="Controls whether the model should answer as an integer or JSON.",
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
        function_parameters=[
            FunctionParameterAnnotation(
                name="provider",
                function_name="run_math_model",
                parameter_name="provider",
                label="Model provider",
                description="Selects the backend provider used for the model call.",
                type_name="Literal[ollama, openrouter]",
                role_candidates=["control"],
                allowed_values=["ollama", "openrouter"],
                provenance="human",
            )
        ],
    )

    assert overlay.functions[0].role_candidates == ["runner"]
    assert overlay.functions[1].label == "Evaluate exact answer"
    assert overlay.function_parameters[0].function_name == "run_math_model"
    assert overlay.function_parameters[0].parameter_name == "provider"
    assert overlay.function_parameters[0].type_name == (
        "Literal[ollama, openrouter]"
    )
    assert overlay.function_parameters[0].role_candidates == ["control"]
    assert overlay.function_parameters[0].allowed_values == ["ollama", "openrouter"]
    assert overlay.variables[0].role_candidates == ["independent", "control"]
    assert overlay.variables[0].provenance == "human"


def test_domain_runtime_accepts_domain_callable_registries_only() -> None:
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
    assert "statistic_registry" not in runtime.model_dump()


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
