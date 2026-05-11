from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Any, cast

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
    RehearsalQuery,
    Scene,
)
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.run_logger import jsonable, save_experiment_log

DEFAULT_RUNS_SUBDIR = "rehearsal_instruction"


@dataclass(frozen=True)
class RehearsalInstructionExperiment:
    pre_read_payload: dict[str, Any]
    retrieval_payload: dict[str, Any]
    post_read_payload: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run pre-read query planning, retrieval, and post-read rehearsal "
            "instruction generation for one actor."
        )
    )
    parser.add_argument("--character-name", "--scene-character-name", required=True)
    parser.add_argument(
        "--based-on-character",
        "--based-on-character-name",
        dest="based_on_character",
        required=True,
    )
    parser.add_argument(
        "--new-scene-premise",
        "--scene",
        dest="new_scene_premise",
        required=True,
        help="Scene premise or stage text.",
    )
    parser.add_argument(
        "--source-corpus-id",
        "--source-id",
        dest="source_corpus_id",
        required=True,
        help="Corpus id to retrieve from for this actor.",
    )
    parser.add_argument(
        "--actor-id",
        default=DEFAULT_ACTOR_ID,
        help=f"Optional actor id. Default: {DEFAULT_ACTOR_ID}.",
    )
    parser.add_argument(
        "--scene-id",
        default=DEFAULT_SCENE_ID,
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
    return parser.parse_args()


def default_rehearsal_instruction_runs_dir(settings: Settings) -> Path:
    return settings.project_root / "runs" / DEFAULT_RUNS_SUBDIR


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
    )
    scene = Scene(scene_id=scene_id, premise=new_scene_premise)

    query_plan = rehearsal_service.generate_pre_read_query(actor, scene)
    pre_read_info = build_pre_read_query_info(
        character_name=character_name,
        based_on_character=based_on_character,
        scene_text=new_scene_premise,
        actor_id=actor_id,
        source_corpus_id=source_corpus_id,
        scene_id=scene_id,
        settings=resolved_settings,
        query_prompt_path=rehearsal_service.query_prompt_path,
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
    instruction = rehearsal_service.generate_post_read_instruction(
        actor=actor,
        scene=scene,
        fragments=chunks,
    )
    post_read_info = build_post_read_info(
        post_read_input=post_read_input,
        settings=resolved_settings,
        post_read_prompt_path=rehearsal_service.post_read_prompt_path,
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


def main() -> None:
    args = parse_args()
    settings = load_settings()
    experiment = build_rehearsal_instruction_experiment(
        character_name=args.character_name,
        based_on_character=args.based_on_character,
        new_scene_premise=args.new_scene_premise,
        source_corpus_id=args.source_corpus_id,
        actor_id=args.actor_id,
        scene_id=args.scene_id,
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
