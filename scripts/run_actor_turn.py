from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_post_read import DEFAULT_ACTOR_ID
from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    SourceReference,
)
from storylab.rag_lab.run_logger import jsonable, save_experiment_log

DEFAULT_RUNS_SUBDIR = "actor_turn"


class ActorTurnArgs(argparse.Namespace):
    instruction_log: Path | None
    actor_instructions: str | None
    character_name: str | None
    based_on_character: str | None
    source_corpus_id: str | None
    actor_id: str | None
    instruction_id: str | None
    supporting_sources_json: str | None
    model_name: str | None
    temperature: float | None
    proposed_conversation_item: str
    show_info: bool
    save_log: bool
    log_dir: str | None


@dataclass(frozen=True)
class ActorTurnInput:
    actor: ActorConfig
    instruction: ActorRehearsalInstruction
    input_mode: str
    instruction_log_path: str | None = None
    proposed_conversation_item: str = ""


@dataclass(frozen=True)
class ActorTurnExperiment:
    actor_turn_info: dict[str, Any]
    actor_turn: ActorTurn


def parse_args(argv: Sequence[str] | None = None) -> ActorTurnArgs:
    parser = argparse.ArgumentParser(description="Generate one actor turn.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--rehearsal-instruction-log",
        "--post-read-log",
        dest="instruction_log",
        type=Path,
        help=(
            "Path to a saved run_rehearsal_instruction or run_post_read JSON log."
        ),
    )
    input_group.add_argument(
        "--actor-instructions",
        help="Inline actor rehearsal instructions.",
    )
    parser.add_argument("--character-name", "--scene-character-name")
    parser.add_argument(
        "--based-on-character",
        "--based-on-character-name",
        dest="based_on_character",
    )
    parser.add_argument("--source-corpus-id")
    parser.add_argument("--actor-id", default=None)
    parser.add_argument("--instruction-id", default=None)
    parser.add_argument(
        "--supporting-sources-json",
        default=None,
        help="Inline JSON list of SourceReference-compatible objects.",
    )
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--proposed-conversation-item", default="")
    parser.add_argument(
        "--show-info",
        action="store_true",
        help="Print the full actor-turn payload instead of only the turn.",
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save actor-turn prompt metadata and output.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/actor_turn.",
    )
    return cast(ActorTurnArgs, parser.parse_args(argv, namespace=ActorTurnArgs()))


def default_actor_turn_runs_dir(settings: Settings) -> Path:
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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def parse_supporting_sources_json(raw_json: str | None) -> list[SourceReference]:
    if raw_json is None:
        return []
    payload = json.loads(raw_json)
    if not isinstance(payload, list):
        raise ValueError("supporting sources must be a JSON list.")
    return [SourceReference.model_validate(source) for source in payload]


def _first_supporting_source(
    instruction: ActorRehearsalInstruction,
) -> SourceReference | None:
    return instruction.supporting_sources[0] if instruction.supporting_sources else None


def load_actor_turn_input_from_instruction_log(
    path: Path | str,
    *,
    character_name: str | None = None,
    based_on_character: str | None = None,
    source_corpus_id: str | None = None,
    actor_id: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    proposed_conversation_item: str = "",
) -> ActorTurnInput:
    log_path = Path(path)
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("instruction log must be a JSON object.")

    post_read_payload = _nested_dict(payload, "post_read")
    if not post_read_payload and (
        payload.get("run_type") == "rehearsal_post_read"
        or isinstance(payload.get("post_read_info"), dict)
    ):
        post_read_payload = payload
    instruction_payload = post_read_payload.get("instruction") or payload.get(
        "instruction"
    )
    if not isinstance(instruction_payload, dict):
        raise ValueError("instruction log must contain an instruction.")

    instruction = ActorRehearsalInstruction.model_validate(instruction_payload)
    first_source = _first_supporting_source(instruction)
    post_read_input = _nested_dict(post_read_payload, "post_read_info", "input")
    pre_read_input = _nested_dict(payload, "pre_read", "pre_read_info", "input")
    retrieval_corpus = _nested_dict(payload, "retrieval", "retrieval_info", "corpus")

    resolved_character = (
        character_name
        or post_read_input.get("character_name")
        or pre_read_input.get("scene_character_name")
        or pre_read_input.get("character_name")
    )
    resolved_based_on_character = (
        based_on_character
        or post_read_input.get("based_on_character")
        or pre_read_input.get("based_on_character_name")
        or pre_read_input.get("based_on_character")
    )
    resolved_actor_id = (
        actor_id
        or post_read_input.get("actor_id")
        or pre_read_input.get("actor_id")
        or (first_source.actor_id if first_source else None)
        or DEFAULT_ACTOR_ID
    )
    resolved_source_corpus_id = (
        source_corpus_id
        or pre_read_input.get("source_corpus_id")
        or retrieval_corpus.get("corpus_id")
        or (first_source.corpus_id if first_source else None)
    )

    return ActorTurnInput(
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
            source_corpus_id=_required_text(
                (
                    resolved_source_corpus_id
                    if isinstance(resolved_source_corpus_id, str)
                    else None
                ),
                "source_corpus_id",
            ),
            llm_settings=LLMSettings(
                model=model_name,
                temperature=temperature,
            ),
        ),
        instruction=instruction,
        input_mode=(
            "post_read_log"
            if payload.get("run_type") == "rehearsal_post_read"
            else "rehearsal_instruction_log"
        ),
        instruction_log_path=str(log_path),
        proposed_conversation_item=proposed_conversation_item,
    )


def load_actor_turn_input_from_rehearsal_instruction_log(
    path: Path | str,
    *,
    character_name: str | None = None,
    based_on_character: str | None = None,
    source_corpus_id: str | None = None,
    actor_id: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    proposed_conversation_item: str = "",
) -> ActorTurnInput:
    return load_actor_turn_input_from_instruction_log(
        path,
        character_name=character_name,
        based_on_character=based_on_character,
        source_corpus_id=source_corpus_id,
        actor_id=actor_id,
        model_name=model_name,
        temperature=temperature,
        proposed_conversation_item=proposed_conversation_item,
    )


def build_actor_turn_input_from_cli(
    *,
    character_name: str | None,
    based_on_character: str | None,
    source_corpus_id: str | None,
    actor_instructions: str | None,
    actor_id: str | None = None,
    instruction_id: str | None = None,
    supporting_sources_json: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    proposed_conversation_item: str = "",
) -> ActorTurnInput:
    return ActorTurnInput(
        actor=ActorConfig(
            actor_id=actor_id or DEFAULT_ACTOR_ID,
            character_name=_required_text(character_name, "character_name"),
            based_on_character=_required_text(
                based_on_character, "based_on_character"
            ),
            source_corpus_id=_required_text(source_corpus_id, "source_corpus_id"),
            llm_settings=LLMSettings(
                model=model_name,
                temperature=temperature,
            ),
        ),
        instruction=ActorRehearsalInstruction(
            instruction_id=instruction_id or "instruction-inline",
            instruction=_required_text(actor_instructions, "actor_instructions"),
            supporting_sources=parse_supporting_sources_json(supporting_sources_json),
            created_at=_utc_now(),
        ),
        input_mode="inline",
        proposed_conversation_item=proposed_conversation_item,
    )


def build_actor_turn_info(
    *,
    actor_turn_input: ActorTurnInput,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "input": {
            "mode": actor_turn_input.input_mode,
            "character_name": actor_turn_input.actor.character_name,
            "actor_id": actor_turn_input.actor.actor_id,
            "based_on_character": actor_turn_input.actor.based_on_character,
            "source_corpus_id": actor_turn_input.actor.source_corpus_id,
            "instruction_id": actor_turn_input.instruction.instruction_id,
            "scene_state": "",
            "recent_dialogue": "",
            "proposed_conversation_item": (
                actor_turn_input.proposed_conversation_item
            ),
        },
        "llm": build_llm_log_info(llm_settings),
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
    }
    if actor_turn_input.instruction_log_path:
        info["input"]["instruction_log_path"] = actor_turn_input.instruction_log_path
    return info


def build_actor_turn_log_payload(experiment: ActorTurnExperiment) -> dict[str, Any]:
    return {
        "run_type": "actor_turn",
        "actor_turn_info": experiment.actor_turn_info,
        "actor_turn": experiment.actor_turn,
    }


def build_actor_turn_output(
    experiment: ActorTurnExperiment,
    *,
    show_info: bool = False,
) -> dict[str, Any]:
    if show_info:
        return cast(dict[str, Any], jsonable(build_actor_turn_log_payload(experiment)))
    return {
        "run_type": "actor_turn",
        "actor_turn": experiment.actor_turn.model_dump(mode="json"),
    }


def build_actor_turn_experiment(
    *,
    actor_turn_input: ActorTurnInput,
    settings: Settings | None = None,
) -> ActorTurnExperiment:
    resolved_settings = settings or load_settings()
    service = ActorService(settings=resolved_settings)
    llm_settings = service.resolve_turn_llm_settings(actor_turn_input.actor)
    actor_turn = service.generate_turn(
        actor_turn_input.actor,
        actor_turn_input.instruction,
        llm_settings=llm_settings,
        proposed_conversation_item=actor_turn_input.proposed_conversation_item,
    )
    return ActorTurnExperiment(
        actor_turn_info=build_actor_turn_info(
            actor_turn_input=actor_turn_input,
            settings=resolved_settings,
            llm_settings=llm_settings,
        ),
        actor_turn=actor_turn,
    )


def main() -> None:
    args = parse_args()
    settings = load_settings()

    if args.instruction_log:
        actor_turn_input = load_actor_turn_input_from_instruction_log(
            args.instruction_log,
            character_name=args.character_name,
            based_on_character=args.based_on_character,
            source_corpus_id=args.source_corpus_id,
            actor_id=args.actor_id,
            model_name=args.model_name,
            temperature=args.temperature,
            proposed_conversation_item=args.proposed_conversation_item,
        )
    else:
        actor_turn_input = build_actor_turn_input_from_cli(
            character_name=args.character_name,
            based_on_character=args.based_on_character,
            source_corpus_id=args.source_corpus_id,
            actor_instructions=args.actor_instructions,
            actor_id=args.actor_id,
            instruction_id=args.instruction_id,
            supporting_sources_json=args.supporting_sources_json,
            model_name=args.model_name,
            temperature=args.temperature,
            proposed_conversation_item=args.proposed_conversation_item,
        )

    experiment = build_actor_turn_experiment(
        actor_turn_input=actor_turn_input,
        settings=settings,
    )

    if args.save_log:
        log_path = save_experiment_log(
            build_actor_turn_log_payload(experiment),
            runs_dir=(
                Path(args.log_dir)
                if args.log_dir
                else default_actor_turn_runs_dir(settings)
            ),
        )
        print(f"Actor turn log saved to {log_path}", file=sys.stderr)

    print(
        json.dumps(
            build_actor_turn_output(experiment, show_info=args.show_info),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
