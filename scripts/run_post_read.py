from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RetrievedChunk,
    Scene,
)
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.run_logger import save_experiment_log

DEFAULT_RUNS_SUBDIR = "rehearsal_post_read"
DEFAULT_ACTOR_ID = "actor-experiment"
DEFAULT_SCENE_ID = "scene-experiment"


@dataclass(frozen=True)
class PostReadInput:
    actor: ActorConfig
    scene: Scene
    retrieved_chunks: list[RetrievedChunk]
    query_used: str
    query_id: str
    input_mode: str
    retrieval_log_path: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate rehearsal post-read actor instructions."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--retrieval-log",
        type=Path,
        help="Path to a saved retrieval JSON log.",
    )
    input_group.add_argument(
        "--retrieved-chunks-json",
        help="Inline JSON list of RetrievedChunk-compatible objects.",
    )
    parser.add_argument("--character-name", "--scene-character-name")
    parser.add_argument(
        "--based-on-character",
        "--based-on-character-name",
        dest="based_on_character",
    )
    parser.add_argument("--scene", help="Scene premise or stage text.")
    parser.add_argument("--source-corpus-id")
    parser.add_argument(
        "--actor-id",
        default=None,
        help="Actor id. Defaults to pre-read actor id when available, else actor-experiment.",
    )
    parser.add_argument(
        "--query-id",
        default=None,
        help="Query id. Defaults to the pre-read query id when available.",
    )
    parser.add_argument(
        "--scene-id",
        default=None,
        help="Scene id. Defaults to pre-read scene id when available, else scene-experiment.",
    )
    parser.add_argument(
        "--query-used",
        default=None,
        help="Retrieval query text for inline chunk mode. Defaults to the scene text.",
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save prompt inputs, retrieved chunks, and instruction.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/rehearsal_post_read.",
    )
    return parser.parse_args()


def default_post_read_runs_dir(settings: Settings) -> Path:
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


def _required_text(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        raise ValueError(f"{name} is required.")
    return value


def _nested_dict(payload: dict[str, Any], *keys: str) -> dict[str, Any]:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key)
    return current if isinstance(current, dict) else {}


def parse_retrieved_chunks_json(
    raw_json: str,
    *,
    default_corpus_id: str | None = None,
) -> list[RetrievedChunk]:
    payload = json.loads(raw_json)
    return parse_retrieved_chunks_payload(payload, default_corpus_id=default_corpus_id)


def parse_retrieved_chunks_payload(
    payload: Any,
    *,
    default_corpus_id: str | None = None,
) -> list[RetrievedChunk]:
    raw_chunks = payload.get("retrieved_chunks") if isinstance(payload, dict) else payload
    if not isinstance(raw_chunks, list):
        raise ValueError("Retrieved chunks must be a JSON list.")

    chunks: list[RetrievedChunk] = []
    for raw_chunk in raw_chunks:
        if not isinstance(raw_chunk, dict):
            raise ValueError("Every retrieved chunk must be a JSON object.")
        chunk_payload = dict(raw_chunk)
        if default_corpus_id and not chunk_payload.get("corpus_id"):
            chunk_payload["corpus_id"] = default_corpus_id
        if "metadata" not in chunk_payload:
            chunk_payload["metadata"] = {}
        chunks.append(RetrievedChunk.model_validate(chunk_payload))
    return chunks


def load_post_read_input_from_retrieval_log(
    path: Path | str,
    *,
    character_name: str | None = None,
    based_on_character: str | None = None,
    scene_text: str | None = None,
    actor_id: str | None = None,
    source_corpus_id: str | None = None,
    scene_id: str | None = None,
    query_id: str | None = None,
) -> PostReadInput:
    log_path = Path(path)
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    retrieval_info = _nested_dict(payload, "retrieval_info")
    query_info = _nested_dict(retrieval_info, "query")
    query_source = _nested_dict(query_info, "source")
    pre_read_input = _nested_dict(query_source, "pre_read_input")

    resolved_character = (
        character_name
        or pre_read_input.get("scene_character_name")
        or pre_read_input.get("character_name")
    )
    resolved_based_on_character = (
        based_on_character
        or pre_read_input.get("based_on_character_name")
        or pre_read_input.get("based_on_character")
    )
    resolved_scene = scene_text or pre_read_input.get("scene")
    resolved_corpus_id = (
        source_corpus_id
        or payload.get("corpus_id")
        or _nested_dict(retrieval_info, "corpus").get("corpus_id")
        or pre_read_input.get("source_corpus_id")
    )
    resolved_actor_id = actor_id or pre_read_input.get("actor_id") or DEFAULT_ACTOR_ID
    resolved_scene_id = scene_id or pre_read_input.get("scene_id") or DEFAULT_SCENE_ID
    resolved_query_id = query_id if query_id is not None else query_source.get("query_id", "")
    query_used = str(query_info.get("text") or "")

    if not isinstance(resolved_corpus_id, str) or not resolved_corpus_id.strip():
        raise ValueError("source corpus id is required.")

    return PostReadInput(
        actor=ActorConfig(
            actor_id=str(resolved_actor_id),
            character_name=_required_text(
                resolved_character if isinstance(resolved_character, str) else None,
                "character_name",
            ),
            based_on_character=_required_text(
                (
                    resolved_based_on_character
                    if isinstance(resolved_based_on_character, str)
                    else None
                ),
                "based_on_character",
            ),
            source_corpus_id=resolved_corpus_id,
        ),
        scene=Scene(
            scene_id=str(resolved_scene_id),
            premise=_required_text(
                resolved_scene if isinstance(resolved_scene, str) else None,
                "scene",
            ),
        ),
        retrieved_chunks=parse_retrieved_chunks_payload(
            payload,
            default_corpus_id=resolved_corpus_id,
        ),
        query_used=query_used or "retrieval log query",
        query_id=str(resolved_query_id or ""),
        input_mode="retrieval_log",
        retrieval_log_path=str(log_path),
    )


def build_post_read_input_from_inline_chunks(
    *,
    character_name: str | None,
    based_on_character: str | None,
    scene_text: str | None,
    source_corpus_id: str | None,
    retrieved_chunks_json: str,
    actor_id: str | None = None,
    scene_id: str | None = None,
    query_id: str | None = None,
    query_used: str | None = None,
) -> PostReadInput:
    resolved_scene = _required_text(scene_text, "scene")
    resolved_corpus_id = _required_text(source_corpus_id, "source_corpus_id")
    return PostReadInput(
        actor=ActorConfig(
            actor_id=actor_id or DEFAULT_ACTOR_ID,
            character_name=_required_text(character_name, "character_name"),
            based_on_character=_required_text(
                based_on_character, "based_on_character"
            ),
            source_corpus_id=resolved_corpus_id,
        ),
        scene=Scene(scene_id=scene_id or DEFAULT_SCENE_ID, premise=resolved_scene),
        retrieved_chunks=parse_retrieved_chunks_json(
            retrieved_chunks_json,
            default_corpus_id=resolved_corpus_id,
        ),
        query_used=(query_used or resolved_scene),
        query_id=query_id or "",
        input_mode="inline_chunks",
    )


def _chunk_previews(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "corpus_id": chunk.corpus_id,
            "chunk_id": chunk.chunk_id,
            "score": chunk.score,
            "preview": " ".join(chunk.text.split())[:300],
        }
        for chunk in chunks
    ]


def build_post_read_info(
    *,
    post_read_input: PostReadInput,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    input_info: dict[str, Any] = {
        "mode": post_read_input.input_mode,
        "character_name": post_read_input.actor.character_name,
        "based_on_character": post_read_input.actor.based_on_character,
        "actor_id": post_read_input.actor.actor_id,
        "scene_id": post_read_input.scene.scene_id,
        "scene": post_read_input.scene.premise,
        "query_id": post_read_input.query_id,
    }
    if post_read_input.retrieval_log_path:
        input_info["retrieval_log_path"] = post_read_input.retrieval_log_path

    info: dict[str, Any] = {
        "input": input_info,
        "llm": build_llm_log_info(llm_settings),
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
    }
    if post_read_input.input_mode == "inline_chunks":
        info["retrieval"] = {
            "retrieved_chunk_previews": _chunk_previews(post_read_input.retrieved_chunks),
        }
    return info


def build_post_read_output(
    *,
    post_read_info: dict[str, Any],
    instruction: ActorRehearsalInstruction,
) -> dict[str, Any]:
    return {
        "run_type": "rehearsal_post_read",
        "post_read_info": post_read_info,
        "instruction": instruction.model_dump(mode="json"),
    }


def main() -> None:
    args = parse_args()
    settings = load_settings()

    if args.retrieval_log:
        post_read_input = load_post_read_input_from_retrieval_log(
            args.retrieval_log,
            character_name=args.character_name,
            based_on_character=args.based_on_character,
            scene_text=args.scene,
            actor_id=args.actor_id,
            source_corpus_id=args.source_corpus_id,
            scene_id=args.scene_id,
            query_id=args.query_id,
        )
    else:
        post_read_input = build_post_read_input_from_inline_chunks(
            character_name=args.character_name,
            based_on_character=args.based_on_character,
            scene_text=args.scene,
            source_corpus_id=args.source_corpus_id,
            retrieved_chunks_json=args.retrieved_chunks_json,
            actor_id=args.actor_id,
            scene_id=args.scene_id,
            query_id=args.query_id,
            query_used=args.query_used,
        )

    service = RehearsalService(settings=settings)
    llm_settings = service.resolve_post_read_llm_settings()
    instruction = service.generate_post_read_instruction(
        actor=post_read_input.actor,
        scene=post_read_input.scene,
        fragments=post_read_input.retrieved_chunks,
        llm_settings=llm_settings,
    )
    post_read_info = build_post_read_info(
        post_read_input=post_read_input,
        settings=settings,
        llm_settings=llm_settings,
    )
    output = build_post_read_output(
        post_read_info=post_read_info,
        instruction=instruction,
    )

    if args.save_log:
        log_path = save_experiment_log(
            output,
            runs_dir=(
                Path(args.log_dir)
                if args.log_dir
                else default_post_read_runs_dir(settings)
            ),
        )
        print(f"Rehearsal post-read log saved to {log_path}", file=sys.stderr)

    print(json.dumps(output, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
