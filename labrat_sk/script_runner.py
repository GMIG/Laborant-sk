from __future__ import annotations

import multiprocessing
from queue import Empty
from typing import Any

from pydantic import BaseModel

from labrat_sk.models import (
    DomainRuntime,
    ExecutionResult,
    ExperimentDesign,
    FinalObservationScalar,
    LabratSessionState,
)
from labrat_sk.planner_tools import (
    SCRIPT_LOCAL_EVALUATOR_HELPERS,
    check_saved_script,
)
from labrat_sk.statistics import STATISTIC_FUNCTIONS


_GENERAL_SAFE_BUILTINS = {"range": range, "sum": sum}
_SCRIPT_LOCAL_SAFE_BUILTINS = {
    "abs": abs,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "str": str,
}


def execute_checked_script(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    *,
    timeout_seconds: float = 30.0,
) -> ExecutionResult:
    if (
        session.current_script is None
        or session.latest_script_check is None
        or not session.latest_script_check.passed
    ):
        return _store_failure(session, "no checked script is ready to execute")
    if timeout_seconds <= 0:
        return _store_failure(session, "script execution timeout must be positive")

    fresh_check = check_saved_script(
        session.current_script.script,
        domain_runtime,
        session.experiment_design,
    )
    if not fresh_check.passed:
        session.latest_script_check = fresh_check
        return _store_failure(session, "checked script failed fresh safety check")

    child_result = _execute_with_timeout(
        session.current_script.script,
        domain_runtime,
        session.experiment_design,
        timeout_seconds,
    )
    if not child_result.success:
        return _store_failure(
            session,
            child_result.error or "script execution failed",
        )
    session.latest_execution_result = child_result
    return child_result


def _execute_with_timeout(
    script: str,
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
    timeout_seconds: float,
) -> ExecutionResult:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_execute_script_child,
        args=(script, domain_runtime, design, queue),
    )
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        return ExecutionResult(
            success=False,
            error=f"script execution timed out after {timeout_seconds:g} seconds",
        )
    try:
        payload = queue.get(timeout=1)
    except Empty:
        return ExecutionResult(
            success=False,
            error="script execution process exited without result",
        )
    return ExecutionResult.model_validate(payload)


def _execute_script_child(
    script: str,
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
    queue: Any,
) -> None:
    try:
        globals_dict = _execution_globals(domain_runtime, design)
        locals_dict: dict[str, Any] = {}
        exec(script, globals_dict, locals_dict)
        result = _execution_result_from_locals(locals_dict)
    except Exception as error:
        result = ExecutionResult(success=False, error=str(error))
    queue.put(result.model_dump(mode="python"))


def _execution_globals(
    domain_runtime: DomainRuntime,
    design: ExperimentDesign | None,
) -> dict[str, Any]:
    safe_builtins = dict(_GENERAL_SAFE_BUILTINS)
    for helper_name in _declared_builtin_helpers(design):
        safe_builtins[helper_name] = _SCRIPT_LOCAL_SAFE_BUILTINS[helper_name]
    return {
        "__builtins__": safe_builtins,
        **domain_runtime.model_registry,
        **domain_runtime.function_registry,
        **{statistic.name: statistic.function for statistic in STATISTIC_FUNCTIONS},
    }


def _declared_builtin_helpers(design: ExperimentDesign | None) -> set[str]:
    if design is None or design.selected_evaluator_name:
        return set()
    return {
        helper.name
        for helper in design.script_local_evaluator_helpers
        if helper.name in _SCRIPT_LOCAL_SAFE_BUILTINS
        and helper.name in SCRIPT_LOCAL_EVALUATOR_HELPERS
        and helper.rationale.strip()
    }


def _execution_result_from_locals(locals_dict: dict[str, Any]) -> ExecutionResult:
    for name in ("trial_results", "observations", "statistics"):
        if name not in locals_dict:
            raise ValueError(f"script did not produce required output: {name}")
    observations = _validate_observations(locals_dict["observations"])
    statistics = _validate_statistics(locals_dict["statistics"])
    return ExecutionResult(
        success=True,
        trial_results=_to_json_like(locals_dict["trial_results"]),
        observations=observations,
        statistics=statistics,
    )


def _validate_observations(value: Any) -> dict[str, list[FinalObservationScalar]]:
    if not isinstance(value, dict):
        raise ValueError("observations must be a condition-keyed object")
    observations: dict[str, list[FinalObservationScalar]] = {}
    for condition, values in value.items():
        if not isinstance(condition, str):
            raise ValueError("observation condition keys must be strings")
        if not isinstance(values, list):
            raise ValueError(f"observations for {condition} must be a list")
        checked_values: list[FinalObservationScalar] = []
        for index, item in enumerate(values):
            if type(item) not in (bool, int, float):
                raise ValueError(
                    f"observation {condition}[{index}] must be bool, int, or float"
                )
            checked_values.append(item)
        observations[condition] = checked_values
    return observations


def _validate_statistics(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("statistics must be an object")
    return {str(key): _to_json_like(item) for key, item in value.items()}


def _store_failure(session: LabratSessionState, error: str) -> ExecutionResult:
    session.status.execution_feedback_count += 1
    result = ExecutionResult(success=False, error=error)
    session.latest_execution_result = result
    return result


def _to_json_like(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_json_like(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_json_like(item) for key, item in value.items()}
    if value is None or type(value) in (bool, int, float, str):
        return value
    return str(value)
