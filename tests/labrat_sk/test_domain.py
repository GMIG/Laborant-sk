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


def test_load_toy_math_domain_runtime_does_not_execute_domain_functions(
    monkeypatch: Any,
) -> None:
    def fail_if_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("domain function should not be executed while loading")

    monkeypatch.setitem(LABRAT_FUNCTIONS, "run_math_model", fail_if_called)

    runtime = load_toy_math_domain_runtime()

    assert runtime.function_registry["run_math_model"] is fail_if_called
