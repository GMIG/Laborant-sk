from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.actor_prompt import generate_actor_response
from storylab.rag_lab.config import load_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.models import ActorPromptInput
from storylab.rag_lab.run_logger import save_experiment_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full StoryLab RAG Lab flow.")
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--actor-name", required=True)
    parser.add_argument("--cue", required=True)
    parser.add_argument("--target-actor-name", default=None)
    parser.add_argument("--pressure-type", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--scene-setup", required=True)
    parser.add_argument("--director-instruction", required=True)
    parser.add_argument("--recent-dialogue", default=None)
    return parser.parse_args()


def build_retrieval_query(
    actor_name: str,
    cue: str,
    target_actor_name: str | None = None,
    pressure_type: str | None = None,
) -> str:
    parts = [
        actor_name,
        target_actor_name or "",
        pressure_type or "",
        cue,
    ]
    return " ".join(part for part in parts if part.strip())


def main() -> None:
    args = parse_args()
    settings = load_settings()
    corpus_service = CorpusService(settings=settings)
    query_used = build_retrieval_query(
        actor_name=args.actor_name,
        cue=args.cue,
        target_actor_name=args.target_actor_name,
        pressure_type=args.pressure_type,
    )
    fragments = corpus_service.retrieve(args.corpus_id, query=query_used, top_k=args.top_k)

    actor_input = ActorPromptInput(
        actor_name=args.actor_name,
        scene_setup=args.scene_setup,
        director_instruction=args.director_instruction,
        recent_dialogue=args.recent_dialogue,
        source_fragments=fragments,
    )
    actor_output, actor_prompt = generate_actor_response(actor_input, settings=settings)

    log_path = save_experiment_log(
        {
            "corpus_id": args.corpus_id,
            "retrieval_request": {
                "actor_name": args.actor_name,
                "cue": args.cue,
                "target_actor_name": args.target_actor_name,
                "pressure_type": args.pressure_type,
                "top_k": args.top_k,
            },
            "query_used": query_used,
            "retrieved_chunk_ids": [fragment.chunk_id for fragment in fragments],
            "retrieved_chunk_previews": [
                {
                    "chunk_id": fragment.chunk_id,
                    "score": fragment.score,
                    "preview": " ".join(fragment.text.split())[:300],
                }
                for fragment in fragments
            ],
            "actor_prompt_input": actor_input,
            "actor_prompt": actor_prompt,
            "actor_output": actor_output,
            "model_names": {
                "chat_model": settings.chat_model,
                "embedding_model": settings.active_embedding_model,
            },
            "configuration": {
                "top_k": args.top_k,
            },
        },
        runs_dir=settings.rag_runs_dir,
    )

    print(
        json.dumps(
            {
                "log_path": str(log_path),
                "query_used": query_used,
                "actor_output": actor_output,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
