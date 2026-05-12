from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Any, Sequence, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    Scene,
    SourceReference,
    TakeResult,
)
from storylab.rag_lab.run_logger import jsonable, save_experiment_log
from storylab.rag_lab.take_manager import TakeManager

DEFAULT_RUNS_SUBDIR = "take"


@dataclass(frozen=True)
class TakeInput:
    actors: list[ActorConfig]
    instructions: list[ActorRehearsalInstruction]
    scene: Scene
    input_mode: str
    post_read_log_paths: list[str]


@dataclass(frozen=True)
class TakeExperiment:
    take_info: dict[str, Any]
    take_result: TakeResult


@dataclass(frozen=True)
class _PostReadActorInput:
    actor: ActorConfig
    instruction: ActorRehearsalInstruction
    scene: Scene
    post_read_log_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a lightweight take from two rehearsal post-read logs."
    )
    parser.add_argument(
        "post_read_logs",
        nargs=2,
        type=Path,
        metavar="POST_READ_LOG",
        help="Path to a rehearsal_post_read JSON log.",
    )
    parser.add_argument("--scene", help="Scene premise or stage text.")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save take inputs and output.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/take.",
    )
    parser.add_argument(
        "--actor-llm-settings-json",
        default=None,
        help="JSON object mapping actor_id to LLMSettings-compatible overrides.",
    )
    return parser.parse_args()


def default_take_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / DEFAULT_RUNS_SUBDIR


def build_llm_log_info(llm_settings: LLMSettings) -> dict[str, Any]:
    return {
        "model": llm_settings.model,
        "temperature": llm_settings.temperature,
        "max_tokens": llm_settings.max_tokens,
        "prompt_path": (
            str(llm_settings.prompt_path)
            if llm_settings.prompt_path is not None
            else None
        ),
        "reasoning": llm_settings.reasoning,
    }


def parse_actor_llm_settings_json(
    raw_json: str | None,
) -> dict[str, LLMSettings]:
    if raw_json is None:
        return {}
    payload = json.loads(raw_json)
    if not isinstance(payload, dict):
        raise ValueError("actor LLM settings must be a JSON object.")
    return {
        str(actor_id): LLMSettings.model_validate(settings)
        for actor_id, settings in payload.items()
    }


def _required_text(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        raise ValueError(f"{name} is required.")
    return value


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _nested_dict(payload: dict[str, Any], *keys: str) -> dict[str, Any]:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key)
    return current if isinstance(current, dict) else {}


def _first_supporting_source(
    instruction: ActorRehearsalInstruction,
) -> SourceReference | None:
    return instruction.supporting_sources[0] if instruction.supporting_sources else None


def _load_post_read_actor_input(path: Path | str) -> _PostReadActorInput:
    log_path = Path(path)
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("post-read log must be a JSON object.")
    if payload.get("run_type") != "rehearsal_post_read":
        raise ValueError("post-read log must have run_type rehearsal_post_read.")

    post_read_input = _nested_dict(payload, "post_read_info", "input")
    instruction_payload = payload.get("instruction")
    if not isinstance(instruction_payload, dict):
        raise ValueError("post-read log must contain an instruction.")

    instruction = ActorRehearsalInstruction.model_validate(instruction_payload)
    first_source = _first_supporting_source(instruction)
    actor_id = (
        _optional_text(post_read_input.get("actor_id"))
        or (first_source.actor_id if first_source else None)
    )
    character_name = _required_text(
        _optional_text(post_read_input.get("character_name")),
        "character_name",
    )
    source_corpus_id = (
        _optional_text(post_read_input.get("source_corpus_id"))
        or (first_source.corpus_id if first_source else None)
    )

    return _PostReadActorInput(
        actor=ActorConfig(
            actor_id=_required_text(actor_id, "actor_id"),
            character_name=character_name,
            based_on_character=(
                _optional_text(post_read_input.get("based_on_character"))
                or character_name
            ),
            source_corpus_id=_required_text(
                source_corpus_id,
                "source_corpus_id",
            ),
        ),
        instruction=instruction,
        scene=Scene(
            scene_id=_required_text(
                _optional_text(post_read_input.get("scene_id")),
                "scene_id",
            ),
            premise=_required_text(
                _optional_text(post_read_input.get("scene")),
                "scene",
            ),
        ),
        post_read_log_path=str(log_path),
    )


def load_take_input_from_post_read_logs(
    post_read_logs: Sequence[Path | str],
    *,
    scene_text: str | None = None,
) -> TakeInput:
    if len(post_read_logs) != 2:
        raise ValueError("exactly two rehearsal_post_read logs are required.")

    actor_inputs = [
        _load_post_read_actor_input(log_path) for log_path in post_read_logs
    ]
    scene = actor_inputs[0].scene
    for actor_input in actor_inputs[1:]:
        if actor_input.scene.scene_id != scene.scene_id:
            raise ValueError("post-read logs must have the same scene_id.")

    return TakeInput(
        actors=[actor_input.actor for actor_input in actor_inputs],
        instructions=[actor_input.instruction for actor_input in actor_inputs],
        scene=Scene(
            scene_id=scene.scene_id,
            premise=_required_text(
                _optional_text(scene_text) or scene.premise,
                "scene",
            ),
        ),
        input_mode="post_read_logs",
        post_read_log_paths=[
            actor_input.post_read_log_path for actor_input in actor_inputs
        ],
    )


def build_take_info(
    *,
    take_input: TakeInput,
    max_turns: int,
    settings: Settings,
    actor_service: ActorService,
    actor_llm_settings: dict[str, LLMSettings] | None,
) -> dict[str, Any]:
    return {
        "input": {
            "mode": take_input.input_mode,
            "post_read_log_paths": take_input.post_read_log_paths,
            "scene_id": take_input.scene.scene_id,
            "scene": take_input.scene.premise,
            "max_turns": max_turns,
            "actors": [
                {
                    "actor_id": actor.actor_id,
                    "character_name": actor.character_name,
                    "based_on_character": actor.based_on_character,
                    "source_corpus_id": actor.source_corpus_id,
                    "instruction_id": instruction.instruction_id,
                }
                for actor, instruction in zip(
                    take_input.actors,
                    take_input.instructions,
                    strict=True,
                )
            ],
        },
        "llm": {
            "actor_turn_default": build_llm_log_info(settings.actor_turn),
            "actor_effective": build_actor_llm_settings_log(
                actor_service=actor_service,
                actors=take_input.actors,
                actor_llm_settings=actor_llm_settings,
                include_all_actors=True,
            ),
            "actor_overrides": build_actor_llm_settings_log(
                actor_service=actor_service,
                actors=take_input.actors,
                actor_llm_settings=actor_llm_settings,
            ),
        },
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
    }


def build_actor_llm_settings_log(
    *,
    actor_service: ActorService,
    actors: list[ActorConfig],
    actor_llm_settings: dict[str, LLMSettings] | None,
    include_all_actors: bool = False,
) -> dict[str, dict[str, Any]]:
    actors_by_id = {actor.actor_id: actor for actor in actors}
    actor_ids = actors_by_id if include_all_actors else (actor_llm_settings or {})
    return {
        actor_id: build_llm_log_info(
            actor_service.resolve_turn_llm_settings(
                actors_by_id[actor_id],
                (actor_llm_settings or {}).get(actor_id),
            )
        )
        for actor_id in actor_ids
    }


def build_take_experiment(
    *,
    take_input: TakeInput,
    max_turns: int,
    actor_llm_settings: dict[str, LLMSettings] | None = None,
    settings: Settings | None = None,
) -> TakeExperiment:
    resolved_settings = settings or load_settings()
    actor_service = ActorService(settings=resolved_settings)
    manager = TakeManager(actor_service=actor_service)
    take_result = manager.run_take(
        actors=take_input.actors,
        instructions=take_input.instructions,
        scene=take_input.scene,
        max_turns=max_turns,
        actor_llm_settings=actor_llm_settings,
    )
    return TakeExperiment(
        take_info=build_take_info(
            take_input=take_input,
            max_turns=max_turns,
            settings=resolved_settings,
            actor_service=actor_service,
            actor_llm_settings=actor_llm_settings,
        ),
        take_result=take_result,
    )


def build_take_log_payload(experiment: TakeExperiment) -> dict[str, Any]:
    return {
        "run_type": "take",
        "take_info": experiment.take_info,
        "take_result": experiment.take_result,
    }


def build_take_output(experiment: TakeExperiment) -> dict[str, Any]:
    return cast(dict[str, Any], jsonable(build_take_log_payload(experiment)))


def main() -> None:
    args = parse_args()
    settings = load_settings()
    take_input = load_take_input_from_post_read_logs(
        args.post_read_logs,
        scene_text=args.scene,
    )
    actor_llm_settings = parse_actor_llm_settings_json(args.actor_llm_settings_json)
    experiment = build_take_experiment(
        take_input=take_input,
        max_turns=args.max_turns,
        actor_llm_settings=actor_llm_settings,
        settings=settings,
    )
    output = build_take_output(experiment)

    if args.save_log:
        log_path = save_experiment_log(
            output,
            runs_dir=(
                Path(args.log_dir) if args.log_dir else default_take_runs_dir(settings)
            ),
        )
        print(f"Take log saved to {log_path}", file=sys.stderr)

    print(json.dumps(output, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
