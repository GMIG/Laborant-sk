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
