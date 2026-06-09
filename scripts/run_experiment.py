from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from char_lab.services.actor import ActorService
from char_lab.config import Settings, load_settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RecentDialogueEntry,
    RehearsalQuery,
    RetrievedChunk,
    Scene,
)
from char_lab.services.rehearsal import RehearsalService
from char_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)
from char_lab.services.take import TakeManager


EXPERIMENT_VERSION = 1


def jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass(frozen=True)
class OperationSpec:
    argument_types: dict[str, Any]
    defaults: dict[str, Any]
    call: Callable[["ExperimentRunner", dict[str, Any]], Awaitable[Any]]


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _filename_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise ValueError(f"referenced file does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _is_experiment_output(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("experiment_version") == EXPERIMENT_VERSION
        and "result" in payload
    )


def _is_plain_path_reference(value: str) -> bool:
    return value.lower().endswith(".json")


def _validate_experiment_output(payload: Any, path: Path) -> dict[str, Any]:
    if not _is_experiment_output(payload):
        raise ValueError(f"reference is not an experiment output: {path}")
    return payload


def _select_from_experiment_output(payload: dict[str, Any], selector: str) -> Any:
    if selector == "result":
        return payload["result"]
    if not selector.startswith("input."):
        raise ValueError(f"unsupported selector: {selector}")

    field_name = selector.removeprefix("input.")
    if not field_name or "." in field_name:
        raise ValueError(f"unsupported selector: {selector}")

    input_payload = payload.get("input")
    if not isinstance(input_payload, dict):
        raise ValueError("experiment output input must be an object")
    if field_name not in input_payload:
        raise ValueError(f"missing selected input field: {field_name}")
    return input_payload[field_name]


def _looks_like_explicit_reference(value: dict[str, Any]) -> bool:
    return "from_experiment_output" in value or "select" in value


def _settings_payload(settings: Settings) -> dict[str, Any]:
    sanitized = settings.model_copy(update={"openrouter_api_key": None})
    return sanitized.model_dump(mode="json")


async def _call_generate_pre_read_query(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.generate_pre_read_query(
        actor=args["actor"],
        scene=args["scene"],
        llm_settings=args["llm_settings"],
        evidence_category_count=args["evidence_category_count"],
    )


async def _call_retrieve_rehearsal_fragments(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.retrieve_rehearsal_fragments(
        actor=args["actor"],
        query_plan=args["query_plan"],
        top_k=args["top_k"],
    )


async def _call_generate_post_read_instruction(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.generate_post_read_instruction(
        actor=args["actor"],
        scene=args["scene"],
        fragments=args["fragments"],
        llm_settings=args["llm_settings"],
    )


async def _call_generate_turn(runner: ExperimentRunner, args: dict[str, Any]) -> Any:
    return await runner.actor_service.generate_turn(
        actor=args["actor"],
        instruction=args["instruction"],
        scene=args["scene"],
        recent_dialogue=args["recent_dialogue"],
        llm_settings=args["llm_settings"],
        director_instruction=args["director_instruction"],
    )


async def _call_run_take(runner: ExperimentRunner, args: dict[str, Any]) -> Any:
    return await runner.take_manager.run_take(
        actors=args["actors"],
        instructions=args["instructions"],
        scene=args["scene"],
        max_turns=args["max_turns"],
        actor_llm_settings=args["actor_llm_settings"],
        director_instruction=args["director_instruction"],
    )


OPERATION_SPECS: dict[str, OperationSpec] = {
    "generate_pre_read_query": OperationSpec(
        argument_types={
            "actor": ActorConfig,
            "scene": Scene,
            "llm_settings": LLMSettings | None,
            "evidence_category_count": int | None,
        },
        defaults={"llm_settings": None, "evidence_category_count": None},
        call=_call_generate_pre_read_query,
    ),
    "retrieve_rehearsal_fragments": OperationSpec(
        argument_types={
            "actor": ActorConfig,
            "query_plan": RehearsalQuery,
            "top_k": int | None,
        },
        defaults={"top_k": None},
        call=_call_retrieve_rehearsal_fragments,
    ),
    "generate_post_read_instruction": OperationSpec(
        argument_types={
            "actor": ActorConfig,
            "scene": Scene,
            "fragments": list[RetrievedChunk],
            "llm_settings": LLMSettings | None,
        },
        defaults={"llm_settings": None},
        call=_call_generate_post_read_instruction,
    ),
    "generate_turn": OperationSpec(
        argument_types={
            "actor": ActorConfig,
            "instruction": ActorRehearsalInstruction,
            "scene": Scene | None,
            "recent_dialogue": list[RecentDialogueEntry] | None,
            "llm_settings": LLMSettings | None,
            "director_instruction": str,
        },
        defaults={
            "scene": None,
            "recent_dialogue": None,
            "llm_settings": None,
            "director_instruction": "",
        },
        call=_call_generate_turn,
    ),
    "run_take": OperationSpec(
        argument_types={
            "actors": list[ActorConfig],
            "instructions": list[ActorRehearsalInstruction],
            "scene": Scene,
            "max_turns": int,
            "actor_llm_settings": dict[str, LLMSettings] | None,
            "director_instruction": str,
        },
        defaults={"actor_llm_settings": None, "director_instruction": ""},
        call=_call_run_take,
    ),
}


class ExperimentRunner:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        rehearsal_service: Any | None = None,
        actor_service: Any | None = None,
        take_manager: Any | None = None,
        output_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.rehearsal_service = rehearsal_service or RehearsalService(
            settings=self.settings
        )
        self.actor_service = actor_service or ActorService(settings=self.settings)
        self.take_manager = take_manager or TakeManager(
            actor_service=self.actor_service
        )
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else self.settings.runs_dir / "experiments"
        )

    async def run(self, operation: str, input_path: Path | str) -> Path:
        raw_input = _load_json(Path(input_path))
        if not isinstance(raw_input, dict):
            raise ValueError("experiment input must be a JSON object")
        resolved_input = self.resolve_operation_input(operation, raw_input)
        result = await self.execute(operation, resolved_input)
        return self.write_output(operation, resolved_input, result)

    def resolve_operation_input(
        self, operation: str, raw_input: dict[str, Any]
    ) -> dict[str, Any]:
        spec = self._operation_spec(operation)
        unknown_fields = set(raw_input) - set(spec.argument_types)
        if unknown_fields:
            unknown_field = sorted(unknown_fields)[0]
            raise ValueError(f"unknown input field for {operation}: {unknown_field}")

        resolved: dict[str, Any] = {}
        for field_name, expected_type in spec.argument_types.items():
            if field_name in raw_input:
                raw_value = self.resolve_value(raw_input[field_name])
            elif field_name in spec.defaults:
                raw_value = spec.defaults[field_name]
            else:
                raise ValueError(f"missing required input field: {field_name}")

            try:
                resolved[field_name] = TypeAdapter(expected_type).validate_python(
                    raw_value
                )
            except ValidationError as exc:
                raise ValueError(f"invalid input field {field_name}: {exc}") from exc

        return resolved

    def resolve_value(self, value: Any) -> Any:
        if isinstance(value, str) and _is_plain_path_reference(value):
            path = self._resolve_reference_path(value)
            payload = _validate_experiment_output(_load_json(path), path)
            return payload["result"]

        if isinstance(value, list):
            return [self.resolve_value(item) for item in value]

        if isinstance(value, dict):
            if _looks_like_explicit_reference(value):
                return self._resolve_explicit_reference(value)
            return {
                key: self.resolve_value(item)
                if isinstance(item, (dict, list))
                or (isinstance(item, str) and _is_plain_path_reference(item))
                else item
                for key, item in value.items()
            }

        return value

    async def execute(self, operation: str, resolved_input: dict[str, Any]) -> Any:
        spec = self._operation_spec(operation)
        return await spec.call(self, resolved_input)

    def write_output(
        self, operation: str, resolved_input: dict[str, Any], result: Any
    ) -> Path:
        self._operation_spec(operation)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = uuid.uuid4().hex[:8]
        experiment_id = f"exp_{stamp}"
        output_path = (
            self.output_dir / f"{_filename_timestamp()}_{stamp}_{operation}_output.json"
        )
        payload = {
            "experiment_version": EXPERIMENT_VERSION,
            "experiment_id": experiment_id,
            "operation": operation,
            "timestamp": _utc_timestamp(),
            "input": jsonable(resolved_input),
            "result": jsonable(result),
            "settings": jsonable(_settings_payload(self.settings)),
        }
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return output_path

    def _resolve_explicit_reference(self, value: dict[str, Any]) -> Any:
        path_value = value.get("from_experiment_output")
        selector = value.get("select")
        if not isinstance(path_value, str) or not isinstance(selector, str):
            raise ValueError(
                "explicit references require from_experiment_output and select"
            )
        path = self._resolve_reference_path(path_value)
        payload = _validate_experiment_output(_load_json(path), path)
        return _select_from_experiment_output(payload, selector)

    def _resolve_reference_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.settings.project_root / path

    @staticmethod
    def _operation_spec(operation: str) -> OperationSpec:
        try:
            return OPERATION_SPECS[operation]
        except KeyError as exc:
            raise ValueError(f"unknown experiment operation: {operation}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Char Lab experiment.")
    parser.add_argument("operation", choices=sorted(OPERATION_SPECS))
    parser.add_argument("--input", required=True, type=Path)
    add_log_level_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    output_path = asyncio.run(
        ExperimentRunner(settings=settings).run(args.operation, args.input)
    )
    print(output_path)


if __name__ == "__main__":
    main()
