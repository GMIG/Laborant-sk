from __future__ import annotations

from typing import Any

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import DomainRuntime
from toy_math_domain import LABRAT_FUNCTIONS, LABRAT_MODELS


def test_load_toy_math_domain_runtime_returns_manifest_and_registries() -> None:
    runtime = load_toy_math_domain_runtime()

    assert isinstance(runtime, DomainRuntime)
    assert runtime.domain_manifest.domain_id == "toy_math_domain"
    assert runtime.model_registry == LABRAT_MODELS
    assert runtime.function_registry == LABRAT_FUNCTIONS
    assert "statistic_registry" not in runtime.model_dump()
    assert runtime.domain_manifest.variables
    assert runtime.domain_manifest.function_annotations
    annotations = runtime.domain_manifest.function_parameter_annotations
    assert annotations
    annotated_parameters = {
        (annotation.function_name, annotation.parameter_name)
        for annotation in annotations
    }
    assert annotated_parameters == {
        ("run_math_model", "model"),
        ("run_math_model", "provider"),
        ("run_math_model", "timeout_seconds"),
    }
    model = next(
        annotation
        for annotation in annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "model"
    )
    provider = next(
        annotation
        for annotation in annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "provider"
    )
    timeout = next(
        annotation
        for annotation in annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "timeout_seconds"
    )
    assert model.name == "model"
    assert model.role_candidates == ["independent", "control"]
    assert provider.name == "provider"
    assert provider.role_candidates == ["control"]
    assert provider.allowed_values == ["ollama", "openrouter"]
    assert timeout.name == "timeout_seconds"
    assert timeout.role_candidates == ["control"]


def test_load_toy_math_domain_runtime_does_not_execute_domain_functions(
    monkeypatch: Any,
) -> None:
    def fail_if_called(
        operation: object,
        presentation: object,
        model: object,
        *,
        provider: object,
        timeout_seconds: object,
    ) -> object:
        del operation, presentation, model, provider, timeout_seconds
        raise AssertionError("domain function should not be executed while loading")

    monkeypatch.setitem(LABRAT_FUNCTIONS, "run_math_model", fail_if_called)

    runtime = load_toy_math_domain_runtime()

    assert runtime.function_registry["run_math_model"] is fail_if_called
