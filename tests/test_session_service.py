from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    RecentDialogueEntry,
    Scene,
    SourceReference,
    TakeResult,
)
from storylab.rag_lab.session_service import SessionService


def _session_payload(status: str = "take_completed") -> dict[str, Any]:
    return {
        "session_id": "session-room",
        "status": status,
        "scene": {
            "scene_id": "room",
            "description": "Two people clear a room after a death.",
        },
        "actors": [
            {
                "actor_id": "fekla",
                "character_name": "Fekla",
                "based_on_character": "Olenka",
                "source_corpus_id": "chekhov",
            },
            {
                "actor_id": "papa",
                "character_name": "Papa Molo",
                "based_on_character": "Sherlock Holmes",
                "source_corpus_id": "doyle",
            },
        ],
        "default_max_turns": 4,
        "rehearsal_top_k": 2,
    }


def _write_session_seed(tmp_path: Path, payload: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "session.json"
    path.write_text(json.dumps(payload or _session_payload()), encoding="utf-8")
    return path


def _instruction(actor_id: str, corpus_id: str) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id=f"{actor_id}-instruction",
        instruction=f"Instruction for {actor_id}.",
        supporting_sources=[
            SourceReference(
                actor_id=actor_id,
                corpus_id=corpus_id,
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-14T00:00:00+00:00",
    )


class FakeRehearsalService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.version = 0

    def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
    ) -> object:
        self.calls.append({"stage": "query", "actor": actor, "scene": scene})

        class QueryPlan:
            items: list[object] = []

        return QueryPlan()

    def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: object,
        top_k: int | None = None,
    ) -> list[object]:
        self.calls.append({"stage": "retrieve", "actor": actor, "top_k": top_k})
        return []

    def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[object],
    ) -> ActorRehearsalInstruction:
        self.calls.append({"stage": "post", "actor": actor, "scene": scene})
        self.version += 1
        return ActorRehearsalInstruction(
            instruction_id=f"{actor.actor_id}-instruction-{self.version}",
            instruction=f"Instruction v{self.version} for {actor.actor_id}.",
            supporting_sources=[
                SourceReference(
                    actor_id=actor.actor_id,
                    corpus_id=actor.source_corpus_id,
                    chunk_id="chunk_00001",
                )
            ],
            created_at="2026-05-14T00:00:00+00:00",
        )


class FakeTakeManager:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, object] | None = None,
        director_instruction: str = "",
    ) -> TakeResult:
        self.calls.append(
            {
                "actors": actors,
                "instructions": instructions,
                "scene": scene,
                "max_turns": max_turns,
                "director_instruction": director_instruction,
                "actor_llm_settings": actor_llm_settings,
            }
        )
        turn = ActorTurn(
            raw_reply="ACTION: [none]\nLINE: I will not move it.",
            action="[none]",
            line="I will not move it.",
        )
        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id=actors[0].actor_id,
                    character_name=actors[0].character_name,
                    turn=turn,
                )
            ],
        )


def _service(
    tmp_path: Path,
) -> tuple[SessionService, FakeRehearsalService, FakeTakeManager]:
    rehearsal_service = FakeRehearsalService()
    take_manager = FakeTakeManager()
    return (
        SessionService(
            rehearsal_service=rehearsal_service,
            take_manager=take_manager,
            runs_dir=tmp_path / "runs",
        ),
        rehearsal_service,
        take_manager,
    )


def test_create_from_json_file_forces_draft_and_timestamps(tmp_path):
    service, _, _ = _service(tmp_path)

    session = service.create_from_json_file(_write_session_seed(tmp_path))

    assert session.session_id == "session-room"
    assert session.status == "draft"
    assert session.scene.scene_id == "room"
    assert [actor.actor_id for actor in session.actors] == ["fekla", "papa"]
    assert session.default_max_turns == 4
    assert session.rehearsal_top_k == 2
    assert session.created_at is not None
    assert session.updated_at is not None


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda payload: payload.pop("scene"), "scene is required"),
        (lambda payload: payload.update({"actors": []}), "at least one actor"),
    ],
)
def test_create_from_json_file_rejects_missing_required_runtime_state(
    tmp_path,
    mutate,
    match,
):
    payload = _session_payload()
    mutate(payload)
    service, _, _ = _service(tmp_path)

    with pytest.raises(ValueError, match=match):
        service.create_from_json_file(_write_session_seed(tmp_path, payload))


def test_start_rehearsal_runs_all_actors_replaces_instructions_and_clears_take(
    tmp_path,
):
    service, rehearsal_service, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path))
    session.latest_director_instruction = "old pressure"
    session.latest_take_result = TakeResult(scene_id="old", max_turns=1)

    ready = service.start_rehearsal(session)
    first_ids = [
        instruction.instruction_id for instruction in ready.rehearsal_instructions
    ]
    ready = service.start_rehearsal(ready)

    assert ready.status == "ready"
    assert [
        call["top_k"]
        for call in rehearsal_service.calls
        if call["stage"] == "retrieve"
    ] == [2, 2, 2, 2]
    assert len(ready.rehearsal_instructions) == 2
    assert [
        instruction.instruction_id for instruction in ready.rehearsal_instructions
    ] != first_ids
    assert ready.latest_take_result is None
    assert ready.latest_director_instruction == ""


def test_save_rehearsal_writes_one_compatible_log_per_actor(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path))
    session.rehearsal_instructions = [
        _instruction("fekla", "chekhov"),
        _instruction("papa", "doyle"),
    ]

    saved = service.save_rehearsal(session)

    assert len(saved.rehearsal_save_paths) == 2
    payloads = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in saved.rehearsal_save_paths
    ]
    assert {payload["run_type"] for payload in payloads} == {"rehearsal_post_read"}
    assert {
        payload["post_read_info"]["input"]["actor_id"] for payload in payloads
    } == {"fekla", "papa"}
    assert {payload["instruction"]["instruction_id"] for payload in payloads} == {
        "fekla-instruction",
        "papa-instruction",
    }


def test_load_rehearsal_builds_ready_session_from_compatible_logs(tmp_path):
    service, _, _ = _service(tmp_path)
    source = service.create_from_json_file(_write_session_seed(tmp_path))
    source.rehearsal_instructions = [
        _instruction("fekla", "chekhov"),
        _instruction("papa", "doyle"),
    ]
    saved = service.save_rehearsal(source)

    loaded = service.load_rehearsal(saved.rehearsal_save_paths)

    assert loaded.status == "ready"
    assert loaded.scene.scene_id == "room"
    assert [actor.actor_id for actor in loaded.actors] == ["fekla", "papa"]
    assert [actor.source_corpus_id for actor in loaded.actors] == [
        "chekhov",
        "doyle",
    ]
    assert [
        instruction.instruction_id for instruction in loaded.rehearsal_instructions
    ] == ["fekla-instruction", "papa-instruction"]
    assert loaded.latest_take_result is None
    assert loaded.rehearsal_save_paths == saved.rehearsal_save_paths


def test_run_take_stores_explicit_director_instruction(tmp_path):
    service, _, take_manager = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path))
    session.rehearsal_instructions = [
        _instruction("fekla", "chekhov"),
        _instruction("papa", "doyle"),
    ]

    completed = service.run_take(
        session,
        director_instruction="raise the stakes without explaining",
        max_turns=3,
    )

    assert take_manager.calls[0]["max_turns"] == 3
    assert take_manager.calls[0]["director_instruction"] == (
        "raise the stakes without explaining"
    )
    assert completed.status == "take_completed"
    assert completed.latest_director_instruction == (
        "raise the stakes without explaining"
    )
    assert completed.latest_take_result is not None
    assert completed.latest_take_result.max_turns == 3


def test_run_take_rejects_missing_rehearsal_instruction_for_actor(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path))
    session.rehearsal_instructions = [_instruction("fekla", "chekhov")]

    with pytest.raises(ValueError, match="one rehearsal instruction per actor"):
        service.run_take(session, director_instruction="try again")
