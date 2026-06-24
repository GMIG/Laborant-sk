from __future__ import annotations

import inspect
from collections.abc import Callable
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from labrat_sk.models import (
    AnnotationOverlay,
    DomainManifest,
    FieldManifest,
    FunctionManifest,
    FunctionParameterManifest,
    ModelManifest,
    RawManifest,
)


def build_raw_manifest(
    *,
    domain_id: str,
    description: str,
    models: dict[str, type[BaseModel]],
    functions: dict[str, Callable[..., Any]],
) -> RawManifest:
    return RawManifest(
        domain_id=domain_id,
        description=description,
        models=[_build_model_manifest(name, model) for name, model in models.items()],
        functions=[
            _build_function_manifest(name, function)
            for name, function in functions.items()
        ],
    )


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


def _validate_overlay(raw_manifest: RawManifest, overlay: AnnotationOverlay) -> None:
    if overlay.domain_id != raw_manifest.domain_id:
        raise ValueError(
            "Annotation overlay domain_id must match raw manifest domain_id: "
            f"{overlay.domain_id!r} != {raw_manifest.domain_id!r}"
        )

    function_names = {function.name for function in raw_manifest.functions}
    for annotation in overlay.functions:
        if annotation.function_name not in function_names:
            raise ValueError(
                "Annotation overlay references unknown function "
                f"{annotation.function_name!r}"
            )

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
                f"{annotation.function_name}.{annotation.parameter_name}"
            )

    domain_paths = _known_domain_paths(raw_manifest)
    for variable in overlay.variables:
        if variable.domain_path not in domain_paths:
            raise ValueError(
                "Annotation overlay references unknown domain path "
                f"{variable.domain_path!r}"
            )


def _known_domain_paths(raw_manifest: RawManifest) -> set[str]:
    return {
        f"{model.name}.{field.name}"
        for model in raw_manifest.models
        for field in model.fields
    }


def _known_function_parameters(raw_manifest: RawManifest) -> dict[str, set[str]]:
    return {
        function.name: {parameter.name for parameter in function.parameters}
        for function in raw_manifest.functions
    }


def _build_model_manifest(name: str, model: type[BaseModel]) -> ModelManifest:
    if not isinstance(model, type) or not issubclass(model, BaseModel):
        raise TypeError(f"LABRAT_MODELS entry {name!r} must be a Pydantic model class")

    fields = [
        FieldManifest(
            name=field_name,
            type_name=_type_name(field.annotation),
            required=field.is_required(),
            default_repr=_default_repr(field.default),
        )
        for field_name, field in model.model_fields.items()
    ]
    return ModelManifest(name=name, fields=fields)


def _build_function_manifest(
    name: str,
    function: Callable[..., Any],
) -> FunctionManifest:
    if not callable(function):
        raise TypeError(f"LABRAT_FUNCTIONS entry {name!r} must be callable")

    signature = inspect.signature(function)
    type_hints = get_type_hints(function)
    parameters = [
        FunctionParameterManifest(
            name=parameter.name,
            type_name=_type_name(type_hints.get(parameter.name, parameter.annotation)),
            kind=parameter.kind.name,
            required=parameter.default is inspect.Parameter.empty,
            default_repr=_parameter_default_repr(parameter.default),
        )
        for parameter in signature.parameters.values()
    ]
    return FunctionManifest(
        name=name,
        parameters=parameters,
        return_type=_type_name(type_hints.get("return", signature.return_annotation)),
    )


def _default_repr(value: Any) -> str | None:
    if value is PydanticUndefined:
        return None
    return repr(value)


def _parameter_default_repr(value: Any) -> str | None:
    if value is inspect.Parameter.empty:
        return None
    return repr(value)


def _type_name(annotation: Any) -> str:
    if annotation is inspect.Signature.empty:
        return "Any"
    if isinstance(annotation, str):
        return annotation

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        return "Literal[" + ", ".join(str(arg) for arg in args) + "]"
    if origin is list:
        return f"list[{_type_name(args[0])}]" if args else "list"
    if origin is dict:
        if len(args) == 2:
            return f"dict[{_type_name(args[0])}, {_type_name(args[1])}]"
        return "dict"
    if origin in (Union, UnionType):
        return " | ".join(_type_name(arg) for arg in args)
    if isinstance(annotation, type):
        return annotation.__name__

    name = getattr(annotation, "__name__", None)
    if isinstance(name, str):
        return name
    return str(annotation)
