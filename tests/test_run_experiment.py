from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.run_experiment import ExperimentRunner
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    RehearsalQuery,
    RecentDialogueEntry,
    RetrievedChunk,
    Scene,
    TakeResult,
)


def _run(coro):
    return asyncio.run(coro)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="secret-key",
        rehearsal_pre_read=LLMSettings(
            model="pre-model",
            temperature=0,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "pre.md",
        ),
        rehearsal_post_read=LLMSettings(
            model="post-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "post.md",
        ),
        actor_turn=LLMSettings(
            model="actor-model",
            temperature=0.3,
            max_tokens=700,
            prompt_path=tmp_path / "prompts" / "actor.md",
        ),
    )


def _actor_payload(actor_id: str = "anna") -> dict[str, Any]:
    return {
        "actor_id": actor_id,
        "character_name": "Anna",
        "based_on_character": "Anna Karenina",
        "source_corpus_id": "anna-karenina",
        "llm_settings": None,
    }


def _scene_payload() -> dict[str, Any]:
    return {
        "scene_id": "room-after-party",
        "description": "Anna and Vronsky speak privately after a public slight.",
        "stage_description": None,
        "surroundings": "A quiet room away from the guests.",
        "premise": "Anna wants composure.",
        "initial_conversation_item": "the public slight",
        "constraints": ["Keep the exchange tense and restrained."],
    }


def _query_payload() -> dict[str, Any]:
    return {
        "query_id": "query-1",
        "actor_id": "anna",
        "source_corpus_id": "anna-karenina",
        "scene_id": "room-after-party",
        "items": [
            {
                "selected_category": "relationships",
                "why_this_category": "needed",
                "query": "Anna social pressure restraint",
            }
        ],
        "raw_response": None,
        "created_at": "2026-05-15T00:00:00+00:00",
    }


def _chunk_payload(chunk_id: str = "chunk-1") -> dict[str, Any]:
    return {
        "corpus_id": "anna-karenina",
        "chunk_id": chunk_id,
        "text": "Anna speaks carefully under pressure.",
        "score": 0.12,
        "metadata": {"chapter": 1},
    }


def _instruction_payload(actor_id: str = "anna") -> dict[str, Any]:
    return {
        "instruction_id": f"instruction-{actor_id}",
        "instruction": "Keep restraint as pressure.",
        "supporting_sources": [
            {
                "actor_id": actor_id,
                "corpus_id": "anna-karenina",
                "chunk_id": "chunk-1",
            }
        ],
        "created_at": "2026-05-15T00:00:00+00:00",
        "raw_response": None,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeRehearsalService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        llm_settings: LLMSettings | None = None,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery:
        self.calls.append(
            (
                "generate_pre_read_query",
                {
                    "actor": actor,
                    "scene": scene,
                    "llm_settings": llm_settings,
                    "evidence_category_count": evidence_category_count,
                },
            )
        )
        return RehearsalQuery.model_validate(_query_payload())

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            (
                "retrieve_rehearsal_fragments",
                {"actor": actor, "query_plan": query_plan, "top_k": top_k},
            )
        )
        return [RetrievedChunk.model_validate(_chunk_payload())]

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
        llm_settings: LLMSettings | None = None,
    ) -> ActorRehearsalInstruction:
        self.calls.append(
            (
                "generate_post_read_instruction",
                {
                    "actor": actor,
                    "scene": scene,
                    "fragments": fragments,
                    "llm_settings": llm_settings,
                },
            )
        )
        return ActorRehearsalInstruction.model_validate(_instruction_payload())


class FakeActorService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
        llm_settings: LLMSettings | None = None,
        director_instruction: str = "",
    ) -> ActorTurn:
        self.calls.append(
            {
                "actor": actor,
                "instruction": instruction,
                "scene": scene,
                "recent_dialogue": recent_dialogue,
                "llm_settings": llm_settings,
                "director_instruction": director_instruction,
            }
        )
        return ActorTurn(
            raw_reply="ACTION: folds the letter\nLINE: I will answer later.",
            action="folds the letter",
            line="I will answer later.",
        )


class FakeTakeManager:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, LLMSettings] | None = None,
        director_instruction: str = "",
    ) -> TakeResult:
        self.calls.append(
            {
                "actors": actors,
                "instructions": instructions,
                "scene": scene,
                "max_turns": max_turns,
                "actor_llm_settings": actor_llm_settings,
                "director_instruction": director_instruction,
            }
        )
        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id=actors[0].actor_id,
                    character_name=actors[0].character_name,
                    turn=ActorTurn(
                        raw_reply="ACTION: waits\nLINE: Say it.",
                        action="waits",
                        line="Say it.",
                    ),
                )
            ],
        )


def _runner(
    tmp_path: Path,
    *,
    rehearsal_service: FakeRehearsalService | None = None,
    actor_service: FakeActorService | None = None,
    take_manager: FakeTakeManager | None = None,
) -> ExperimentRunner:
    return ExperimentRunner(
        settings=_settings(tmp_path),
        rehearsal_service=rehearsal_service,
        actor_service=actor_service,
        take_manager=take_manager,
    )


def test_inline_raw_input_is_validated_dispatched_and_written(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    input_path = _write_json(
        tmp_path / "input.json",
        {"actor": _actor_payload(), "scene": _scene_payload(), "llm_settings": None},
    )

    output_path = _run(
        _runner(tmp_path, rehearsal_service=service).run(
            "generate_pre_read_query", input_path
        )
    )

    call_name, call = service.calls[0]
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert call_name == "generate_pre_read_query"
    assert isinstance(call["actor"], ActorConfig)
    assert isinstance(call["scene"], Scene)
    assert call["llm_settings"] is None
    assert call["evidence_category_count"] is None
    assert output_path.name.endswith("_generate_pre_read_query_output.json")
    assert output["experiment_version"] == 1
    assert output["operation"] == "generate_pre_read_query"
    assert output["input"]["actor"]["actor_id"] == "anna"
    assert output["result"]["query_id"] == "query-1"
    assert output["settings"]["openrouter_api_key"] is None


def test_pre_read_accepts_explicit_evidence_category_count(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    input_path = _write_json(
        tmp_path / "input.json",
        {
            "actor": _actor_payload(),
            "scene": _scene_payload(),
            "evidence_category_count": 4,
        },
    )

    _run(
        _runner(tmp_path, rehearsal_service=service).run(
            "generate_pre_read_query",
            input_path,
        )
    )

    _, call = service.calls[0]
    assert call["evidence_category_count"] == 4


def test_plain_path_reference_uses_previous_output_result(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    previous_output = _write_json(
        tmp_path / "previous_output.json",
        {
            "experiment_version": 1,
            "experiment_id": "exp_previous",
            "operation": "generate_pre_read_query",
            "timestamp": "2026-05-15T00:00:00Z",
            "input": {"actor": _actor_payload(), "scene": _scene_payload()},
            "result": _query_payload(),
            "settings": {},
        },
    )
    input_path = _write_json(
        tmp_path / "retrieve_input.json",
        {
            "actor": _actor_payload(),
            "query_plan": str(previous_output),
            "top_k": 5,
        },
    )

    _run(
        _runner(tmp_path, rehearsal_service=service).run(
            "retrieve_rehearsal_fragments", input_path
        )
    )

    _, call = service.calls[0]
    assert isinstance(call["query_plan"], RehearsalQuery)
    assert call["query_plan"].query_id == "query-1"
    assert call["top_k"] == 5


def test_explicit_selectors_load_result_and_input_field(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    previous_output = _write_json(
        tmp_path / "post_read_input_output.json",
        {
            "experiment_version": 1,
            "experiment_id": "exp_previous",
            "operation": "retrieve_rehearsal_fragments",
            "timestamp": "2026-05-15T00:00:00Z",
            "input": {"actor": _actor_payload(), "scene": _scene_payload()},
            "result": [_chunk_payload()],
            "settings": {},
        },
    )
    input_path = _write_json(
        tmp_path / "post_read_input.json",
        {
            "actor": {
                "from_experiment_output": str(previous_output),
                "select": "input.actor",
            },
            "scene": {
                "from_experiment_output": str(previous_output),
                "select": "input.scene",
            },
            "fragments": {
                "from_experiment_output": str(previous_output),
                "select": "result",
            },
            "llm_settings": None,
        },
    )

    _run(
        _runner(tmp_path, rehearsal_service=service).run(
            "generate_post_read_instruction", input_path
        )
    )

    _, call = service.calls[0]
    assert call["actor"].actor_id == "anna"
    assert call["scene"].scene_id == "room-after-party"
    assert [fragment.chunk_id for fragment in call["fragments"]] == ["chunk-1"]


def test_unsupported_selector_is_rejected(tmp_path: Path) -> None:
    previous_output = _write_json(
        tmp_path / "previous_output.json",
        {
            "experiment_version": 1,
            "experiment_id": "exp_previous",
            "operation": "generate_pre_read_query",
            "timestamp": "2026-05-15T00:00:00Z",
            "input": {"actor": _actor_payload()},
            "result": _query_payload(),
            "settings": {},
        },
    )
    input_path = _write_json(
        tmp_path / "bad_selector.json",
        {
            "actor": {
                "from_experiment_output": str(previous_output),
                "select": "input.actor.actor_id",
            },
            "scene": _scene_payload(),
            "llm_settings": None,
        },
    )

    with pytest.raises(ValueError, match="unsupported selector"):
        _run(_runner(tmp_path).run("generate_pre_read_query", input_path))


def test_missing_input_selector_field_is_rejected(tmp_path: Path) -> None:
    previous_output = _write_json(
        tmp_path / "previous_output.json",
        {
            "experiment_version": 1,
            "experiment_id": "exp_previous",
            "operation": "generate_pre_read_query",
            "timestamp": "2026-05-15T00:00:00Z",
            "input": {"actor": _actor_payload()},
            "result": _query_payload(),
            "settings": {},
        },
    )
    input_path = _write_json(
        tmp_path / "missing_selector.json",
        {
            "actor": {
                "from_experiment_output": str(previous_output),
                "select": "input.scene",
            },
            "scene": _scene_payload(),
            "llm_settings": None,
        },
    )

    with pytest.raises(ValueError, match="missing selected input field"):
        _run(_runner(tmp_path).run("generate_pre_read_query", input_path))


def test_unknown_operation_name_is_rejected(tmp_path: Path) -> None:
    input_path = _write_json(tmp_path / "input.json", {})

    with pytest.raises(ValueError, match="unknown experiment operation"):
        _run(_runner(tmp_path).run("delete_everything", input_path))


def test_run_take_validates_inputs_and_passes_director_instruction(
    tmp_path: Path,
) -> None:
    take_manager = FakeTakeManager()
    input_path = _write_json(
        tmp_path / "take_input.json",
        {
            "actors": [_actor_payload("anna"), _actor_payload("vronsky")],
            "instructions": [
                _instruction_payload("anna"),
                _instruction_payload("vronsky"),
            ],
            "scene": _scene_payload(),
            "max_turns": 4,
            "actor_llm_settings": {
                "anna": {
                    "model": "anna-model",
                    "temperature": 0.4,
                    "max_tokens": 600,
                    "prompt_path": None,
                    "reasoning": None,
                }
            },
            "director_instruction": "tighten the room pressure",
        },
    )

    _run(_runner(tmp_path, take_manager=take_manager).run("run_take", input_path))

    call = take_manager.calls[0]
    assert [actor.actor_id for actor in call["actors"]] == ["anna", "vronsky"]
    assert [instruction.instruction_id for instruction in call["instructions"]] == [
        "instruction-anna",
        "instruction-vronsky",
    ]
    assert call["scene"].scene_id == "room-after-party"
    assert call["max_turns"] == 4
    assert call["actor_llm_settings"] == {
        "anna": LLMSettings(
            model="anna-model",
            temperature=0.4,
            max_tokens=600,
        )
    }
    assert call["director_instruction"] == "tighten the room pressure"


def test_only_approved_input_templates_exist() -> None:
    template_dir = Path("experiment_input_templates")

    assert sorted(path.name for path in template_dir.glob("*.json")) == [
        "generate_post_read_instruction_input.json",
        "generate_pre_read_query_input.json",
        "generate_turn_input.json",
        "retrieve_rehearsal_fragments_input.json",
        "run_take_input.json",
    ]


def test_stale_runner_scripts_and_tests_are_removed() -> None:
    stale_paths = [
        "scripts/run_pre_read.py",
        "scripts/run_retrieval.py",
        "scripts/run_post_read.py",
        "scripts/run_rehearsal_instruction.py",
        "scripts/run_actor_turn.py",
        "scripts/run_take.py",
        "scripts/run_preset_rehearsal_and_take.py",
        "scripts/run_rag_lab.py",
        "tests/test_run_pre_read.py",
        "tests/test_run_retrieval.py",
        "tests/test_run_post_read.py",
        "tests/test_run_rehearsal_instruction.py",
        "tests/test_run_actor_turn.py",
        "tests/test_run_take.py",
        "tests/test_run_preset_rehearsal_and_take.py",
    ]

    assert [path for path in stale_paths if Path(path).exists()] == []
