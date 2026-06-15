from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


FunctionRoleCandidate = Literal["runner", "evaluator", "helper"]
VariableRoleCandidate = Literal["independent", "control"]
AnnotationProvenance = Literal["human", "llm", "deterministic"]
ManifestScalar = bool | int | float | str
WorkflowCommandKind = Literal[
    "chat",
    "load_domain",
    "generate_script",
    "execute",
    "generate_report",
    "repair_script_after_execution_failure",
]
PlannerToolName = Literal[
    "read_domain",
    "resolve_experiment_design",
    "run_probe_runner",
    "run_probe_evaluator",
    "save_script",
]
WorkflowPhase = Literal[
    "new",
    "domain_loaded",
    "design_ready",
    "script_ready",
    "blocked",
]
ObservationValueType = Literal["bool", "int", "float", "str"]
FinalObservationScalar = bool | int | float
ChatRole = Literal["user", "assistant", "tool", "system"]
ChatMessageKind = Literal["text", "error", "tool_event", "script", "json", "report"]
ToolEventPhase = Literal["started", "completed", "blocked", "error"]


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
    name: str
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


class FunctionParameterAnnotation(BaseModel):
    name: str
    label: str
    description: str
    function_name: str
    parameter_name: str
    type_name: str
    role_candidates: list[VariableRoleCandidate]
    allowed_values: list[ManifestScalar] | None = None
    provenance: AnnotationProvenance = "human"


class AnnotationOverlay(BaseModel):
    domain_id: str
    variables: list[VariableManifest] = Field(default_factory=list)
    functions: list[FunctionAnnotation] = Field(default_factory=list)
    function_parameters: list[FunctionParameterAnnotation] = Field(
        default_factory=list
    )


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


class DomainRuntime(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    domain_manifest: DomainManifest
    model_registry: dict[str, type[Any]]
    function_registry: dict[str, Callable[..., Any]]


class LabratWorkflowStatus(BaseModel):
    phase: WorkflowPhase = "new"
    loop_iteration_count: int = 0
    script_save_attempts: int = 0
    checker_feedback_count: int = 0
    execution_feedback_count: int = 0
    probe_call_count: int = 0
    last_error: str | None = None


class WorkflowCommand(BaseModel):
    kind: WorkflowCommandKind
    content: str = ""


class LabratChatMessage(BaseModel):
    role: ChatRole
    content: str
    kind: ChatMessageKind = "text"
    payload: dict[str, Any] | None = None


class ToolEvent(BaseModel):
    tool_name: str
    phase: ToolEventPhase
    summary: str
    payload: dict[str, Any] | None = None


class ConditionDefinition(BaseModel):
    condition_id: str
    label: str
    values: dict[str, ManifestScalar] = Field(default_factory=dict)
    rationale: str = ""


class ScriptLocalEvaluatorHelper(BaseModel):
    name: str
    rationale: str


class ExperimentDesign(BaseModel):
    hypothesis: str
    selected_runner_name: str
    selected_evaluator_name: str
    script_local_evaluator_rationale: str = ""
    script_local_evaluator_helpers: list[ScriptLocalEvaluatorHelper] = Field(
        default_factory=list
    )
    selected_independent_variable_name: str
    selected_control_variable_names: list[str] = Field(default_factory=list)
    control_values: dict[str, ManifestScalar] = Field(default_factory=dict)
    conditions: list[ConditionDefinition]
    selected_statistic_function_name: str
    replicates_per_condition: int
    rationale: str = ""


class ProbeRunnerResult(BaseModel):
    runner_name: str
    inputs: dict[str, Any]
    output: ManifestScalar | dict | list | None
    success: bool
    error: str | None = None
    rationale: str = ""


class ProbeEvaluatorResult(BaseModel):
    evaluator_name: str
    runner_output: ManifestScalar | dict | list | None
    output: ManifestScalar | dict | list | None
    adapted_observation: FinalObservationScalar | None = None
    success: bool
    error: str | None = None
    rationale: str = ""


class CheckerIssue(BaseModel):
    code: str
    message: str
    line: int | None = None
    column: int | None = None


class ScriptCheckResult(BaseModel):
    passed: bool
    issues: list[CheckerIssue] = Field(default_factory=list)


class SavedScript(BaseModel):
    script: str
    rationale: str = ""


class ExecutionResult(BaseModel):
    success: bool
    trial_results: ManifestScalar | dict | list | None = None
    observations: dict[str, list[FinalObservationScalar]] | None = None
    statistics: dict[str, Any] | None = None
    error: str | None = None


class ReportResult(BaseModel):
    success: bool
    content: str = ""
    error: str | None = None
    input_summary: dict[str, Any] = Field(default_factory=dict)


class LabratSessionState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str
    status: LabratWorkflowStatus = Field(default_factory=LabratWorkflowStatus)
    chat_messages: list[LabratChatMessage] = Field(default_factory=list)
    visible_tool_events: list[ToolEvent] = Field(default_factory=list)
    domain_manifest: DomainManifest | None = None
    experiment_design: ExperimentDesign | None = None
    current_script: SavedScript | None = None
    latest_script_check: ScriptCheckResult | None = None
    latest_runner_probe: ProbeRunnerResult | None = None
    latest_evaluator_probe: ProbeEvaluatorResult | None = None
    latest_execution_result: ExecutionResult | None = None
    latest_report: ReportResult | None = None
