from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import load_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    SourceReference,
)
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


def build_llm_log_info(llm_settings: LLMSettings) -> dict[str, object]:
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

    actor = ActorConfig(
        actor_id="actor-experiment",
        character_name=args.actor_name,
        based_on_character=args.actor_name,
        source_corpus_id=args.corpus_id,
    )
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-experiment",
        instruction=args.director_instruction,
        supporting_sources=[
            SourceReference(
                actor_id=actor.actor_id,
                corpus_id=fragment.corpus_id,
                chunk_id=fragment.chunk_id,
            )
            for fragment in fragments
        ],
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    actor_service = ActorService(settings=settings)
    llm_settings = actor_service.resolve_turn_llm_settings(actor)
    actor_turn = actor_service.generate_turn(
        actor,
        instruction,
        llm_settings=llm_settings,
    )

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
            "actor": actor,
            "actor_rehearsal_instruction": instruction,
            "actor_turn": actor_turn,
            "actor_output": actor_turn.raw_reply,
            "llm": build_llm_log_info(llm_settings),
            "provider": {
                "openrouter_base_url": settings.openrouter_base_url,
            },
            "embedding": {
                "model": settings.active_embedding_model,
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
                "actor_output": actor_turn.raw_reply,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
