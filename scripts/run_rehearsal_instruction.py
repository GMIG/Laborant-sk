from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
import sys
from pathlib import Path
from typing import Any, cast
import uuid

from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_post_read import (
    DEFAULT_ACTOR_ID,
    DEFAULT_SCENE_ID,
    PostReadInput,
    build_post_read_info,
    build_post_read_output,
)
from scripts.run_pre_read import (
    build_pre_read_query_info,
    build_pre_read_query_log_payload,
)
from scripts.run_retrieval import build_retrieval_log_payload
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.models import (
    ActorConfig,
    CorpusInfo,
    LLMSettings,
    RehearsalQuery,
    Scene,
)
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.run_logger import jsonable, save_experiment_log

DEFAULT_RUNS_SUBDIR = "rehearsal_instruction"
POST_READ_RUNS_SUBDIR = "rehearsal_post_read"


@dataclass(frozen=True)
class RehearsalInstructionExperiment:
    pre_read_payload: dict[str, Any]
    retrieval_payload: dict[str, Any]
    post_read_payload: dict[str, Any]


class RehearsalPresetActor(BaseModel):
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


class RehearsalPresetScene(BaseModel):
    scene_id: str
    description: str

    @field_validator("scene_id", "description")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must be non-empty")
        return value


class RehearsalPreset(BaseModel):
    preset_id: str
    max_turns: int = Field(gt=0)
    top_k: int = Field(gt=0)
    scene: RehearsalPresetScene
    actors: list[RehearsalPresetActor] = Field(min_length=1)

    @field_validator("preset_id")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must be non-empty")
        return value


@dataclass(frozen=True)
class PresetRehearsalPostReadExperiment:
    preset_info: dict[str, Any]
    results: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run pre-read query planning, retrieval, and post-read rehearsal "
            "instruction generation for one actor."
        )
    )
    parser.add_argument(
        "--preset",
        type=Path,
        help="Path to a preset JSON file for multi-actor rehearsal.",
    )
    parser.add_argument("--character-name", "--scene-character-name")
    parser.add_argument(
        "--based-on-character",
        "--based-on-character-name",
        dest="based_on_character",
    )
    parser.add_argument(
        "--new-scene-premise",
        "--scene",
        dest="new_scene_premise",
        help="Scene premise or stage text.",
    )
    parser.add_argument(
        "--source-corpus-id",
        "--source-id",
        dest="source_corpus_id",
        help="Corpus id to retrieve from for this actor.",
    )
    parser.add_argument(
        "--actor-id",
        default=None,
        help=f"Optional actor id. Default: {DEFAULT_ACTOR_ID}.",
    )
    parser.add_argument(
        "--scene-id",
        default=None,
        help=f"Optional scene id. Default: {DEFAULT_SCENE_ID}.",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--show-info",
        action="store_true",
        help="Print the full nested stage payload instead of only the instruction.",
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save the full nested experiment payload to a timestamped JSON log.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/rehearsal_instruction.",
    )
    args = parser.parse_args()
    single_actor_values = [
        args.character_name,
        args.based_on_character,
        args.new_scene_premise,
        args.source_corpus_id,
        args.actor_id,
        args.scene_id,
        args.top_k,
    ]
    if args.preset is not None:
        if any(value is not None for value in single_actor_values):
            parser.error("--preset cannot be combined with single-actor inputs")
        return args

    required_single_actor = {
        "--character-name": args.character_name,
        "--based-on-character": args.based_on_character,
        "--scene": args.new_scene_premise,
        "--source-corpus-id": args.source_corpus_id,
    }
    missing = [name for name, value in required_single_actor.items() if not value]
    if missing:
        parser.error(
            "single-actor mode requires: " + ", ".join(missing)
        )
    return args


def default_rehearsal_instruction_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / DEFAULT_RUNS_SUBDIR


def default_rehearsal_post_read_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / POST_READ_RUNS_SUBDIR


def load_rehearsal_preset(path: Path | str) -> RehearsalPreset:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RehearsalPreset.model_validate(payload)


def build_rehearsal_query_source(
    *,
    query_plan: RehearsalQuery,
    pre_read_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "mode": "rehearsal_pre_read_items",
        "query_id": query_plan.query_id,
        "query_item_count": len(query_plan.items),
        "selected_categories": [item.selected_category for item in query_plan.items],
        "items": [item.model_dump(mode="json") for item in query_plan.items],
        "pre_read_input": pre_read_info["input"],
    }


def build_rehearsal_retrieval_info(
    *,
    corpus_info: CorpusInfo,
    query_plan: RehearsalQuery,
    top_k: int,
    pre_read_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "query": {
            "mode": "rehearsal_pre_read_items",
            "top_k": top_k,
            "source": build_rehearsal_query_source(
                query_plan=query_plan,
                pre_read_info=pre_read_info,
            ),
        },
        "corpus": {
            "corpus_id": corpus_info.corpus_id,
            "title": corpus_info.title,
            "author": corpus_info.author,
            "language": corpus_info.language,
            "chunk_count": corpus_info.chunk_count,
            "source_path": corpus_info.source_path,
            "vector_store_path": corpus_info.vector_store_path,
            "created_at": corpus_info.created_at,
            "status": corpus_info.status,
        },
        "embedding": {
            "model": corpus_info.embedding_model,
        },
        "chunking": corpus_info.splitter_config,
    }


def build_rehearsal_instruction_log_payload(
    experiment: RehearsalInstructionExperiment,
) -> dict[str, Any]:
    return {
        "run_type": "rehearsal_instruction",
        "pre_read": experiment.pre_read_payload,
        "retrieval": experiment.retrieval_payload,
        "post_read": experiment.post_read_payload,
    }


def build_rehearsal_instruction_output(
    experiment: RehearsalInstructionExperiment,
    *,
    show_info: bool = False,
) -> dict[str, Any]:
    if show_info:
        return cast(
            dict[str, Any],
            jsonable(build_rehearsal_instruction_log_payload(experiment)),
        )
    instruction = cast(dict[str, Any], experiment.post_read_payload["instruction"])
    return {
        "run_type": "rehearsal_instruction",
        "instruction": instruction,
    }


def build_rehearsal_instruction_experiment(
    *,
    character_name: str,
    based_on_character: str,
    new_scene_premise: str,
    source_corpus_id: str,
    actor_id: str = DEFAULT_ACTOR_ID,
    scene_id: str = DEFAULT_SCENE_ID,
    top_k: int | None = None,
    llm_settings: LLMSettings | None = None,
    settings: Settings | None = None,
) -> RehearsalInstructionExperiment:
    resolved_settings = settings or load_settings()
    resolved_top_k = (
        resolved_settings.rehearsal_retrieval_top_k if top_k is None else top_k
    )
    corpus_service = CorpusService(settings=resolved_settings)
    rehearsal_service = RehearsalService(
        corpus_service=corpus_service,
        settings=resolved_settings,
    )
    actor = ActorConfig(
        actor_id=actor_id,
        character_name=character_name,
        based_on_character=based_on_character,
        source_corpus_id=source_corpus_id,
        llm_settings=llm_settings,
    )
    scene = Scene(scene_id=scene_id, premise=new_scene_premise)

    pre_read_llm_settings = rehearsal_service.resolve_pre_read_llm_settings(
        llm_settings
    )
    query_plan = rehearsal_service.generate_pre_read_query(
        actor, scene, llm_settings=pre_read_llm_settings
    )
    pre_read_info = build_pre_read_query_info(
        character_name=character_name,
        based_on_character=based_on_character,
        scene_text=new_scene_premise,
        actor_id=actor_id,
        source_corpus_id=source_corpus_id,
        scene_id=scene_id,
        settings=resolved_settings,
        llm_settings=pre_read_llm_settings,
    )
    pre_read_payload = build_pre_read_query_log_payload(
        pre_read_info=pre_read_info,
        query_plan=query_plan,
    )

    corpus_info = corpus_service.registry.load_info(source_corpus_id)
    chunks = rehearsal_service.retrieve_rehearsal_fragments(
        actor=actor,
        query_plan=query_plan,
        top_k=resolved_top_k,
    )
    retrieval_info = build_rehearsal_retrieval_info(
        corpus_info=corpus_info,
        query_plan=query_plan,
        top_k=resolved_top_k,
        pre_read_info=pre_read_info,
    )
    retrieval_payload = build_retrieval_log_payload(
        retrieval_info=retrieval_info,
        chunks=chunks,
    )

    post_read_input = PostReadInput(
        actor=actor,
        scene=scene,
        retrieved_chunks=chunks,
        query_used="per-query rehearsal retrieval",
        query_id=query_plan.query_id,
        input_mode="pipeline",
    )
    post_read_llm_settings = rehearsal_service.resolve_post_read_llm_settings(
        llm_settings
    )
    instruction = rehearsal_service.generate_post_read_instruction(
        actor=actor,
        scene=scene,
        fragments=chunks,
        llm_settings=post_read_llm_settings,
    )
    post_read_info = build_post_read_info(
        post_read_input=post_read_input,
        settings=resolved_settings,
        llm_settings=post_read_llm_settings,
    )
    post_read_payload = build_post_read_output(
        post_read_info=post_read_info,
        instruction=instruction,
    )

    return RehearsalInstructionExperiment(
        pre_read_payload=pre_read_payload,
        retrieval_payload=retrieval_payload,
        post_read_payload=post_read_payload,
    )


def build_preset_rehearsal_post_read_experiment(
    *,
    preset: RehearsalPreset,
    settings: Settings | None = None,
) -> PresetRehearsalPostReadExperiment:
    resolved_settings = settings or load_settings()
    results: list[dict[str, Any]] = []
    for actor in preset.actors:
        experiment = build_rehearsal_instruction_experiment(
            character_name=actor.scene_character_name,
            based_on_character=actor.based_on_character_name,
            new_scene_premise=preset.scene.description,
            source_corpus_id=actor.source_corpus_id,
            actor_id=actor.actor_id,
            scene_id=preset.scene.scene_id,
            top_k=preset.top_k,
            settings=resolved_settings,
        )
        results.append(
            {
                "actor_id": actor.actor_id,
                "pre_read": experiment.pre_read_payload,
                "retrieval": experiment.retrieval_payload,
                "post_read": experiment.post_read_payload,
            }
        )

    return PresetRehearsalPostReadExperiment(
        preset_info=preset.model_dump(mode="json"),
        results=results,
    )


def build_preset_rehearsal_post_read_output(
    experiment: PresetRehearsalPostReadExperiment,
    *,
    show_info: bool = False,
    log_paths: list[Path] | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for index, result in enumerate(experiment.results):
        output_result: dict[str, Any] = {
            "actor_id": result["actor_id"],
            "post_read": result["post_read"],
        }
        if show_info:
            output_result["pre_read"] = result["pre_read"]
            output_result["retrieval"] = result["retrieval"]
        if log_paths is not None:
            output_result["log_path"] = str(log_paths[index])
        results.append(output_result)

    return cast(
        dict[str, Any],
        jsonable(
            {
                "run_type": "preset_rehearsal_post_read",
                "preset_id": experiment.preset_info["preset_id"],
                "results": results,
            }
        ),
    )


def _safe_filename_part(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-_.")
    return safe or "actor"


def save_preset_rehearsal_post_read_logs(
    experiment: PresetRehearsalPostReadExperiment,
    *,
    runs_dir: Path | str,
) -> list[Path]:
    target_dir = Path(runs_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    paths: list[Path] = []
    for result in experiment.results:
        actor_id = str(result["actor_id"])
        path = (
            target_dir
            / f"{timestamp}_{_safe_filename_part(actor_id)}_{uuid.uuid4().hex[:8]}.json"
        )
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **cast(dict[str, Any], result["post_read"]),
        }
        path.write_text(
            json.dumps(jsonable(payload), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def main() -> None:
    args = parse_args()
    settings = load_settings()
    if args.preset is not None:
        experiment = build_preset_rehearsal_post_read_experiment(
            preset=load_rehearsal_preset(args.preset),
            settings=settings,
        )
        log_paths = None
        if args.save_log:
            log_paths = save_preset_rehearsal_post_read_logs(
                experiment,
                runs_dir=(
                    Path(args.log_dir)
                    if args.log_dir
                    else default_rehearsal_post_read_runs_dir(settings)
                ),
            )
            for path in log_paths:
                print(f"Rehearsal post-read log saved to {path}", file=sys.stderr)

        print(
            json.dumps(
                build_preset_rehearsal_post_read_output(
                    experiment,
                    show_info=args.show_info,
                    log_paths=log_paths,
                ),
                indent=2,
                ensure_ascii=True,
            )
        )
        return

    experiment = build_rehearsal_instruction_experiment(
        character_name=cast(str, args.character_name),
        based_on_character=cast(str, args.based_on_character),
        new_scene_premise=cast(str, args.new_scene_premise),
        source_corpus_id=cast(str, args.source_corpus_id),
        actor_id=args.actor_id or DEFAULT_ACTOR_ID,
        scene_id=args.scene_id or DEFAULT_SCENE_ID,
        top_k=args.top_k,
        settings=settings,
    )

    if args.save_log:
        log_path = save_experiment_log(
            build_rehearsal_instruction_log_payload(experiment),
            runs_dir=(
                Path(args.log_dir)
                if args.log_dir
                else default_rehearsal_instruction_runs_dir(settings)
            ),
        )
        print(f"Rehearsal instruction log saved to {log_path}", file=sys.stderr)

    print(
        json.dumps(
            build_rehearsal_instruction_output(
                experiment,
                show_info=args.show_info,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
