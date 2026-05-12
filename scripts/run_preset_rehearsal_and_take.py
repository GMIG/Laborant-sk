from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import sys
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_rehearsal_instruction import (
    RehearsalInstructionExperiment,
    build_rehearsal_instruction_experiment,
)
from scripts.run_take import build_actor_llm_settings_log, build_llm_log_info
from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    Scene,
    TakeResult,
)
from storylab.rag_lab.run_logger import jsonable, save_experiment_log
from storylab.rag_lab.take_manager import TakeManager

DEFAULT_RUNS_SUBDIR = "preset_rehearsal_and_take"


class PresetActor(BaseModel):
    actor_id: str
    scene_character_name: str
    based_on_character_name: str
    source_corpus_id: str
    llm_settings: LLMSettings | None = None

    @field_validator(
        "actor_id",
        "scene_character_name",
        "based_on_character_name",
        "source_corpus_id",
    )
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must be non-empty")
        return value


class PresetScene(BaseModel):
    scene_id: str
    description: str

    @field_validator("scene_id", "description")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must be non-empty")
        return value


class RehearsalAndTakePreset(BaseModel):
    preset_id: str
    max_turns: int = Field(gt=0)
    top_k: int = Field(gt=0)
    scene: PresetScene
    actors: list[PresetActor] = Field(min_length=1)

    @field_validator("preset_id")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must be non-empty")
        return value


@dataclass(frozen=True)
class PresetRehearsalAndTakeExperiment:
    preset_info: dict[str, Any]
    actor_results: list[dict[str, Any]]
    take_result: TakeResult
    take_info: dict[str, Any] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run rehearsal for preset actors, then generate a take."
    )
    parser.add_argument(
        "preset",
        type=Path,
        help="Path to a preset JSON file.",
    )
    parser.add_argument(
        "--show-info",
        action="store_true",
        help="Print the full nested rehearsal and take payload.",
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save the full nested payload.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/preset_rehearsal_and_take.",
    )
    return parser.parse_args()


def default_preset_rehearsal_and_take_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / DEFAULT_RUNS_SUBDIR


def load_preset(path: Path | str) -> RehearsalAndTakePreset:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RehearsalAndTakePreset.model_validate(payload)


def _actor_config(actor: PresetActor) -> ActorConfig:
    return ActorConfig(
        actor_id=actor.actor_id,
        character_name=actor.scene_character_name,
        based_on_character=actor.based_on_character_name,
        source_corpus_id=actor.source_corpus_id,
        llm_settings=actor.llm_settings,
    )


def _scene(preset: RehearsalAndTakePreset) -> Scene:
    return Scene(
        scene_id=preset.scene.scene_id,
        description=preset.scene.description,
    )


def _preset_info(preset: RehearsalAndTakePreset) -> dict[str, Any]:
    return preset.model_dump(mode="json")


def _actor_result(
    actor: PresetActor,
    rehearsal: RehearsalInstructionExperiment,
) -> dict[str, Any]:
    return {
        "actor": actor.model_dump(mode="json"),
        "pre_read": rehearsal.pre_read_payload,
        "retrieval": rehearsal.retrieval_payload,
        "post_read": rehearsal.post_read_payload,
    }


def build_preset_rehearsal_and_take_experiment(
    *,
    preset: RehearsalAndTakePreset,
    settings: Settings | None = None,
) -> PresetRehearsalAndTakeExperiment:
    resolved_settings = settings or load_settings()
    actors = [_actor_config(actor) for actor in preset.actors]
    instructions: list[ActorRehearsalInstruction] = []
    actor_results: list[dict[str, Any]] = []

    for preset_actor in preset.actors:
        rehearsal = build_rehearsal_instruction_experiment(
            character_name=preset_actor.scene_character_name,
            based_on_character=preset_actor.based_on_character_name,
            new_scene_premise=preset.scene.description,
            source_corpus_id=preset_actor.source_corpus_id,
            actor_id=preset_actor.actor_id,
            scene_id=preset.scene.scene_id,
            top_k=preset.top_k,
            settings=resolved_settings,
        )
        instruction_payload = rehearsal.post_read_payload["instruction"]
        instructions.append(
            ActorRehearsalInstruction.model_validate(instruction_payload)
        )
        actor_results.append(_actor_result(preset_actor, rehearsal))

    actor_llm_settings = {
        actor.actor_id: actor.llm_settings
        for actor in preset.actors
        if actor.llm_settings is not None
    }
    actor_service = ActorService(settings=resolved_settings)
    take_result = TakeManager(actor_service=actor_service).run_take(
        actors=actors,
        instructions=instructions,
        scene=_scene(preset),
        max_turns=preset.max_turns,
        actor_llm_settings=actor_llm_settings,
    )
    take_info = {
        "llm": {
            "actor_turn_default": build_llm_log_info(resolved_settings.actor_turn),
            "actor_effective": build_actor_llm_settings_log(
                actor_service=actor_service,
                actors=actors,
                actor_llm_settings=actor_llm_settings,
                include_all_actors=True,
            ),
            "actor_overrides": build_actor_llm_settings_log(
                actor_service=actor_service,
                actors=actors,
                actor_llm_settings=actor_llm_settings,
            ),
        },
        "provider": {
            "openrouter_base_url": resolved_settings.openrouter_base_url,
        },
    }
    return PresetRehearsalAndTakeExperiment(
        preset_info=_preset_info(preset),
        actor_results=actor_results,
        take_result=take_result,
        take_info=take_info,
    )


def build_preset_rehearsal_and_take_log_payload(
    experiment: PresetRehearsalAndTakeExperiment,
) -> dict[str, Any]:
    return {
        "run_type": "preset_rehearsal_and_take",
        "preset_info": experiment.preset_info,
        "actor_results": experiment.actor_results,
        "take_info": experiment.take_info,
        "take_result": experiment.take_result,
    }


def build_preset_rehearsal_and_take_output(
    experiment: PresetRehearsalAndTakeExperiment,
    *,
    show_info: bool = False,
) -> dict[str, Any]:
    if show_info:
        return cast(
            dict[str, Any],
            jsonable(build_preset_rehearsal_and_take_log_payload(experiment)),
        )

    return cast(
        dict[str, Any],
        jsonable(
            {
                "run_type": "preset_rehearsal_and_take",
                "preset_id": experiment.preset_info["preset_id"],
                "take_result": experiment.take_result,
            }
        ),
    )


def main() -> None:
    args = parse_args()
    settings = load_settings()
    preset = load_preset(args.preset)
    experiment = build_preset_rehearsal_and_take_experiment(
        preset=preset,
        settings=settings,
    )

    if args.save_log:
        log_path = save_experiment_log(
            build_preset_rehearsal_and_take_log_payload(experiment),
            runs_dir=(
                Path(args.log_dir)
                if args.log_dir
                else default_preset_rehearsal_and_take_runs_dir(settings)
            ),
        )
        print(f"Preset rehearsal-and-take log saved to {log_path}", file=sys.stderr)

    print(
        json.dumps(
            build_preset_rehearsal_and_take_output(
                experiment,
                show_info=args.show_info,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
