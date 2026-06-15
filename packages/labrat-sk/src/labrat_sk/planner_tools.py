from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from typing import Any, get_type_hints

from pydantic import BaseModel

from labrat_sk.models import (
    CheckerIssue,
    DomainRuntime,
    ExperimentDesign,
    FinalObservationScalar,
    LabratSessionState,
    ProbeEvaluatorResult,
    ProbeRunnerResult,
    SavedScript,
    ScriptCheckResult,
    ScriptLocalEvaluatorHelper,
)
from labrat_sk.planner import (
    ReadDomainArgs,
    ResolveExperimentDesignArgs,
    RunProbeEvaluatorArgs,
    RunProbeRunnerArgs,
    SaveScriptArgs,
)
from labrat_sk.statistics import STATISTIC_FUNCTIONS, statistic_function_by_name


_UNSAFE_CALLS = {
    "__import__",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}
_GENERAL_ALLOWED_CALLS = {"range", "sum"}
_GENERAL_ALLOWED_METHOD_CALLS = {"append", "extend", "items", "keys", "values"}
_SCRIPT_LOCAL_EVALUATOR_CALL_HELPERS = {
    "abs",
    "bool",
    "float",
    "int",
    "len",
    "str",
}
_SCRIPT_LOCAL_EVALUATOR_METHOD_HELPERS = {"lower", "strip", "upper"}
SCRIPT_LOCAL_EVALUATOR_HELPERS = (
    _SCRIPT_LOCAL_EVALUATOR_CALL_HELPERS
    | _SCRIPT_LOCAL_EVALUATOR_METHOD_HELPERS
)


def read_domain(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    args: ReadDomainArgs,
) -> dict[str, Any]:
    del args
    session.domain_manifest = domain_runtime.domain_manifest
    session.status.phase = "domain_loaded"
    return {
        "success": True,
        "domain": domain_runtime.domain_manifest.model_dump(mode="json"),
    }


def resolve_experiment_design(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    args: ResolveExperimentDesignArgs,
) -> dict[str, Any]:
    candidate = ExperimentDesign.model_validate(args.model_dump(mode="python"))
    issues = _experiment_design_issues(session, domain_runtime, candidate)
    if issues:
        return {"success": False, "issues": issues}

    session.experiment_design = candidate
    session.status.phase = "design_ready"
    return {
        "success": True,
        "design": candidate.model_dump(mode="json"),
    }


def run_probe_runner(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    args: RunProbeRunnerArgs,
) -> ProbeRunnerResult:
    function = domain_runtime.function_registry.get(args.runner_name)
    if function is None:
        return _store_runner_probe(
            session,
            ProbeRunnerResult(
                runner_name=args.runner_name,
                inputs=args.inputs,
                output=None,
                success=False,
                error=f"unknown runner: {args.runner_name}",
                rationale=args.rationale,
            ),
        )

    try:
        kwargs = _construct_call_kwargs(function, args.inputs)
        output = function(**kwargs)
        result = ProbeRunnerResult(
            runner_name=args.runner_name,
            inputs=args.inputs,
            output=_to_json_like(output),
            success=True,
            rationale=args.rationale,
        )
    except Exception as error:
        result = ProbeRunnerResult(
            runner_name=args.runner_name,
            inputs=args.inputs,
            output=None,
            success=False,
            error=str(error),
            rationale=args.rationale,
        )
    return _store_runner_probe(session, result)


def run_probe_evaluator(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    args: RunProbeEvaluatorArgs,
) -> ProbeEvaluatorResult:
    function = domain_runtime.function_registry.get(args.evaluator_name)
    runner_output = _resolve_runner_output(session, args)
    if function is None:
        return _store_evaluator_probe(
            session,
            ProbeEvaluatorResult(
                evaluator_name=args.evaluator_name,
                runner_output=runner_output,
                output=None,
                adapted_observation=None,
                success=False,
                error=f"unknown evaluator: {args.evaluator_name}",
                rationale=args.rationale,
            ),
        )
    if runner_output is None:
        return _store_evaluator_probe(
            session,
            ProbeEvaluatorResult(
                evaluator_name=args.evaluator_name,
                runner_output=None,
                output=None,
                adapted_observation=None,
                success=False,
                error="no runner output available",
                rationale=args.rationale,
            ),
        )

    try:
        kwargs = _construct_evaluator_kwargs(function, runner_output)
        output = function(**kwargs)
        result = ProbeEvaluatorResult(
            evaluator_name=args.evaluator_name,
            runner_output=runner_output,
            output=_to_json_like(output),
            adapted_observation=_adapt_observation(output),
            success=True,
            rationale=args.rationale,
        )
    except Exception as error:
        result = ProbeEvaluatorResult(
            evaluator_name=args.evaluator_name,
            runner_output=runner_output,
            output=None,
            adapted_observation=None,
            success=False,
            error=str(error),
            rationale=args.rationale,
        )
    return _store_evaluator_probe(session, result)


def save_script(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    args: SaveScriptArgs,
) -> dict[str, Any]:
    if not args.script.strip():
        return {"success": False, "issues": ["script must be non-empty"]}

    session.current_script = SavedScript(script=args.script, rationale=args.rationale)
    session.latest_execution_result = None
    session.status.script_save_attempts += 1
    check = check_saved_script(args.script, domain_runtime, session.experiment_design)
    session.latest_script_check = check
    if check.passed:
        session.status.phase = "script_ready"
    else:
        session.status.checker_feedback_count += 1
    return {
        "success": check.passed,
        "script": session.current_script.model_dump(mode="json"),
        "check": check.model_dump(mode="json"),
    }


def check_saved_script(
    script: str,
    domain_runtime: DomainRuntime,
    experiment_design: ExperimentDesign | None = None,
) -> ScriptCheckResult:
    try:
        tree = ast.parse(script)
    except SyntaxError as error:
        return ScriptCheckResult(
            passed=False,
            issues=[
                CheckerIssue(
                    code="syntax_error",
                    message=error.msg,
                    line=error.lineno,
                    column=error.offset,
                )
            ],
        )

    allowed_calls = {
        *domain_runtime.model_registry,
        *domain_runtime.function_registry,
        *(statistic.name for statistic in STATISTIC_FUNCTIONS),
    }
    declared_evaluator_helpers = _declared_script_local_evaluator_helpers(
        experiment_design
    )
    issues: list[CheckerIssue] = []
    for node in ast.walk(tree):
        issue = _checker_issue_for_node(
            node,
            allowed_calls,
            declared_evaluator_helpers,
        )
        if issue is not None:
            issues.append(issue)
    return ScriptCheckResult(passed=not issues, issues=issues)


def _experiment_design_issues(
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    design: ExperimentDesign,
) -> list[str]:
    issues: list[str] = []
    if session.domain_manifest is None:
        issues.append("domain manifest is not loaded")

    variable_names = {
        variable.name for variable in domain_runtime.domain_manifest.variables
    }
    runner_independent_names = _runner_parameter_names_by_role(
        domain_runtime,
        design.selected_runner_name,
        "independent",
    )
    runner_control_names = _runner_parameter_names_by_role(
        domain_runtime,
        design.selected_runner_name,
        "control",
    )
    known_independent_names = variable_names | runner_independent_names
    known_control_names = variable_names | runner_control_names
    known_condition_names = variable_names | runner_independent_names

    if design.selected_runner_name not in domain_runtime.function_registry:
        issues.append(f"unknown runner: {design.selected_runner_name}")
    if (
        design.selected_evaluator_name
        and design.selected_evaluator_name not in domain_runtime.function_registry
    ):
        issues.append(f"unknown evaluator: {design.selected_evaluator_name}")
    if not design.selected_evaluator_name:
        if not design.script_local_evaluator_rationale.strip():
            issues.append("script_local_evaluator_rationale is required")
        issues.extend(
            _script_local_evaluator_helper_issues(
                design.script_local_evaluator_helpers
            )
        )
    if design.selected_independent_variable_name not in known_independent_names:
        issues.append(
            f"unknown variable: {design.selected_independent_variable_name}"
        )

    for variable_name in design.selected_control_variable_names:
        if variable_name not in known_control_names:
            issues.append(f"unknown control variable: {variable_name}")
    for variable_name in design.control_values:
        if variable_name not in design.selected_control_variable_names:
            issues.append(f"control value without selected control: {variable_name}")

    if len(design.conditions) < 2:
        issues.append("at least two conditions are required")
    condition_ids = [condition.condition_id for condition in design.conditions]
    if any(not condition_id for condition_id in condition_ids):
        issues.append("condition IDs must be non-empty")
    if len(condition_ids) != len(set(condition_ids)):
        issues.append("condition IDs must be unique")

    for condition in design.conditions:
        if design.selected_independent_variable_name not in condition.values:
            issues.append(
                "condition missing independent variable: "
                f"{condition.condition_id}"
            )
        for variable_name in condition.values:
            if variable_name not in known_condition_names:
                issues.append(f"unknown condition variable: {variable_name}")

    try:
        statistic_function_by_name(design.selected_statistic_function_name)
    except KeyError:
        issues.append(
            f"unknown statistic function: {design.selected_statistic_function_name}"
        )
    if design.replicates_per_condition <= 0:
        issues.append("replicates_per_condition must be positive")
    return issues


def _runner_parameter_names_by_role(
    domain_runtime: DomainRuntime,
    runner_name: str,
    role: str,
) -> set[str]:
    return {
        annotation.name
        for annotation in domain_runtime.domain_manifest.function_parameter_annotations
        if annotation.function_name == runner_name
        and role in annotation.role_candidates
    }


def _construct_call_kwargs(
    function: Callable[..., Any],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    signature = inspect.signature(function)
    type_hints = get_type_hints(function)
    kwargs: dict[str, Any] = {}
    for parameter in signature.parameters.values():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise ValueError(f"unsupported positional-only input: {parameter.name}")
        if parameter.name not in inputs:
            raise ValueError(f"missing input: {parameter.name}")
        annotation = type_hints.get(parameter.name, parameter.annotation)
        kwargs[parameter.name] = _construct_argument(
            parameter.name,
            annotation,
            inputs[parameter.name],
        )
    return kwargs


def _construct_evaluator_kwargs(
    function: Callable[..., Any],
    runner_output: Any,
) -> dict[str, Any]:
    signature = inspect.signature(function)
    parameters = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if len(parameters) != 1:
        raise ValueError("evaluator must accept exactly one argument")
    parameter = parameters[0]
    annotation = get_type_hints(function).get(parameter.name, parameter.annotation)
    return {
        parameter.name: _construct_argument(
            parameter.name,
            annotation,
            runner_output,
        )
    }


def _construct_argument(name: str, annotation: Any, value: Any) -> Any:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if not isinstance(value, dict):
            raise ValueError(f"input {name} must be an object")
        missing_fields = [
            field_name
            for field_name in annotation.model_fields
            if field_name not in value
        ]
        if missing_fields:
            field_name = missing_fields[0]
            raise ValueError(f"missing input: {name}.{field_name}")
        return annotation.model_validate(value)
    return value


def _resolve_runner_output(
    session: LabratSessionState,
    args: RunProbeEvaluatorArgs,
) -> Any:
    if args.runner_output is not None:
        return args.runner_output
    if (
        args.use_latest_runner_probe
        and session.latest_runner_probe is not None
        and session.latest_runner_probe.success
    ):
        return session.latest_runner_probe.output
    return None


def _adapt_observation(output: Any) -> FinalObservationScalar | None:
    if type(output) in (bool, int, float):
        return output
    if isinstance(output, list) and output:
        first = output[0]
        value = getattr(first, "value", None)
        if type(value) in (bool, int, float):
            return value
    return None


def _store_runner_probe(
    session: LabratSessionState,
    result: ProbeRunnerResult,
) -> ProbeRunnerResult:
    session.latest_runner_probe = result
    session.status.probe_call_count += 1
    return result


def _store_evaluator_probe(
    session: LabratSessionState,
    result: ProbeEvaluatorResult,
) -> ProbeEvaluatorResult:
    session.latest_evaluator_probe = result
    session.status.probe_call_count += 1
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


def _script_local_evaluator_helper_issues(
    helpers: list[ScriptLocalEvaluatorHelper],
) -> list[str]:
    issues: list[str] = []
    for helper in helpers:
        if helper.name not in SCRIPT_LOCAL_EVALUATOR_HELPERS:
            issues.append(f"unknown script-local evaluator helper: {helper.name}")
        if not helper.rationale.strip():
            issues.append(
                f"script-local evaluator helper rationale is required: {helper.name}"
            )
    return issues


def _declared_script_local_evaluator_helpers(
    experiment_design: ExperimentDesign | None,
) -> set[str]:
    if (
        experiment_design is None
        or experiment_design.selected_evaluator_name
        or not experiment_design.script_local_evaluator_rationale.strip()
    ):
        return set()
    return {
        helper.name
        for helper in experiment_design.script_local_evaluator_helpers
        if helper.name in SCRIPT_LOCAL_EVALUATOR_HELPERS
        and helper.rationale.strip()
    }


def _checker_issue_for_node(
    node: ast.AST,
    allowed_calls: set[str],
    declared_evaluator_helpers: set[str],
) -> CheckerIssue | None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _issue("import_not_allowed", "Imports are not allowed.", node)
    if isinstance(node, ast.While):
        return _issue("while_not_allowed", "While loops are not allowed.", node)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return _issue(
            "definition_not_allowed",
            "User-defined functions, classes, and lambdas are not allowed.",
            node,
        )
    if isinstance(node, ast.Try):
        return _issue("try_not_allowed", "Try blocks are not allowed.", node)
    if isinstance(node, ast.Call):
        return _checker_issue_for_call(
            node,
            allowed_calls,
            declared_evaluator_helpers,
        )
    if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
        return _issue(
            "dunder_attribute_not_allowed",
            "Dunder attribute access is not allowed.",
            node,
        )
    return None


def _checker_issue_for_call(
    node: ast.Call,
    allowed_calls: set[str],
    declared_evaluator_helpers: set[str],
) -> CheckerIssue | None:
    if isinstance(node.func, ast.Name):
        name = node.func.id
        if name in _UNSAFE_CALLS:
            return _issue("unsafe_call", f"Call is not allowed: {name}", node)
        if name in _SCRIPT_LOCAL_EVALUATOR_CALL_HELPERS:
            if name not in declared_evaluator_helpers:
                return _undeclared_evaluator_helper_issue(name, node)
            return None
        if name not in allowed_calls and name not in _GENERAL_ALLOWED_CALLS:
            return _issue("unknown_call", f"Unknown call: {name}", node)
    elif isinstance(node.func, ast.Attribute):
        name = node.func.attr
        if name in _UNSAFE_CALLS or name.startswith("__"):
            return _issue("unsafe_call", f"Call is not allowed: {name}", node)
        if name in _SCRIPT_LOCAL_EVALUATOR_METHOD_HELPERS:
            if name not in declared_evaluator_helpers:
                return _undeclared_evaluator_helper_issue(name, node)
            return None
        if name not in _GENERAL_ALLOWED_METHOD_CALLS:
            return _issue("unknown_method_call", f"Unknown method call: {name}", node)
    else:
        return _issue("unknown_call", "Unknown dynamic call.", node)
    return None


def _undeclared_evaluator_helper_issue(name: str, node: ast.AST) -> CheckerIssue:
    return _issue(
        "undeclared_evaluator_helper",
        f"Script-local evaluator helper is not declared: {name}",
        node,
    )


def _issue(code: str, message: str, node: ast.AST) -> CheckerIssue:
    return CheckerIssue(
        code=code,
        message=message,
        line=getattr(node, "lineno", None),
        column=getattr(node, "col_offset", None),
    )
