from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import ActorConfig, RehearsalQuery, Scene
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.run_logger import save_experiment_log

DEFAULT_RUNS_SUBDIR = "rehearsal_pre_read"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a rehearsal pre-read RAG query plan from a character and scene."
    )
    parser.add_argument("--character-name", "--scene-character-name", required=True)
    parser.add_argument(
        "--based-on-character",
        "--based-on-character-name",
        dest="based_on_character",
        required=True,
    )
    parser.add_argument("--scene", required=True, help="Scene premise or stage text.")
    parser.add_argument(
        "--actor-id",
        default="actor-experiment",
        help="Optional actor id for the output object. Default: actor-experiment.",
    )
    parser.add_argument(
        "--source-corpus-id",
        default="corpus-experiment",
        help="Optional corpus id placeholder. Query planning does not retrieve from it.",
    )
    parser.add_argument(
        "--scene-id",
        default="scene-experiment",
        help="Optional scene id for the output object. Default: scene-experiment.",
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save prompt inputs, model settings, and generated query plan to a timestamped JSON log.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/rehearsal_pre_read.",
    )
    return parser.parse_args()


def default_pre_read_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / DEFAULT_RUNS_SUBDIR


def build_pre_read_query_experiment(
    *,
    character_name: str,
    based_on_character: str,
    scene_text: str,
    actor_id: str = "actor-experiment",
    source_corpus_id: str = "corpus-experiment",
    scene_id: str = "scene-experiment",
    settings: Settings | None = None,
) -> RehearsalQuery:
    service = RehearsalService(settings=settings or load_settings())
    actor = ActorConfig(
        actor_id=actor_id,
        character_name=character_name,
        based_on_character=based_on_character,
        source_corpus_id=source_corpus_id,
    )
    scene = Scene(scene_id=scene_id, premise=scene_text)
    return service.generate_pre_read_query(actor, scene)


def query_output(
    query_plan: RehearsalQuery, character_name: str, based_on_character: str
) -> dict[str, Any]:
    return {
        "run_type": "rehearsal_pre_read_query",
        "scene_character_name": character_name,
        "based_on_character_name": based_on_character,
        "actor_id": query_plan.actor_id,
        "source_corpus_id": query_plan.source_corpus_id,
        "scene_id": query_plan.scene_id,
        "query_id": query_plan.query_id,
        "raw_response": query_plan.raw_response,
        "queries": [item.model_dump(mode="json") for item in query_plan.items],
        "created_at": query_plan.created_at,
    }


def build_pre_read_query_info(
    *,
    character_name: str,
    based_on_character: str,
    scene_text: str,
    actor_id: str,
    source_corpus_id: str,
    scene_id: str,
    settings: Settings,
    query_prompt_path: Path,
) -> dict[str, Any]:
    return {
        "input": {
            "scene_character_name": character_name,
            "based_on_character_name": based_on_character,
            "scene": scene_text,
            "actor_id": actor_id,
            "source_corpus_id": source_corpus_id,
            "scene_id": scene_id,
        },
        "prompt": {
            "path": str(query_prompt_path),
        },
        "model_names": {
            "rehearsal_pre_read_query_model": settings.rehearsal_pre_read_query_model,
        },
        "configuration": {
            "temperature": 0,
            "max_tokens": settings.max_tokens,
            "openrouter_base_url": settings.openrouter_base_url,
            "rehearsal_pre_read_query_count": settings.rehearsal_pre_read_query_count,
        },
    }


def build_pre_read_query_log_payload(
    *,
    pre_read_info: dict[str, Any],
    query_plan: RehearsalQuery,
) -> dict[str, Any]:
    return {
        "run_type": "rehearsal_pre_read_query",
        "pre_read_info": pre_read_info,
        "query_plan": query_plan,
    }


def main() -> None:
    args = parse_args()
    settings = load_settings()
    service = RehearsalService(settings=settings)
    actor = ActorConfig(
        actor_id=args.actor_id,
        character_name=args.character_name,
        based_on_character=args.based_on_character,
        source_corpus_id=args.source_corpus_id,
    )
    scene = Scene(scene_id=args.scene_id, premise=args.scene)
    query_plan = service.generate_pre_read_query(actor, scene)
    pre_read_info = build_pre_read_query_info(
        character_name=args.character_name,
        based_on_character=args.based_on_character,
        scene_text=args.scene,
        actor_id=args.actor_id,
        source_corpus_id=args.source_corpus_id,
        scene_id=args.scene_id,
        settings=settings,
        query_prompt_path=service.query_prompt_path,
    )

    if args.save_log:
        log_path = save_experiment_log(
            build_pre_read_query_log_payload(
                pre_read_info=pre_read_info,
                query_plan=query_plan,
            ),
            runs_dir=(
                Path(args.log_dir)
                if args.log_dir
                else default_pre_read_runs_dir(settings)
            ),
        )
        print(f"Rehearsal pre-read log saved to {log_path}", file=sys.stderr)

    print(
        json.dumps(
            query_output(
                query_plan, args.character_name, args.based_on_character
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
