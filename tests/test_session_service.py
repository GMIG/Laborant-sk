from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
import logging
import re
from pathlib import Path
from typing import Any

import pytest

from storylab.rag_lab.async_limits import AsyncLimits
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    RecentDialogueEntry,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SourceReference,
    TakeResult,
)
from storylab.rag_lab.session_service import SessionService


def _run(coro):
    return asyncio.run(coro)


def _session_payload(status: str = "draft") -> dict[str, Any]:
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
        "rehearsal_evidence_category_count": 4,
    }


def _ready_session_payload() -> dict[str, Any]:
    payload = _session_payload(status="ready")
    payload["rehearsal_instructions"] = [
        _instruction("fekla", "chekhov").model_dump(mode="json"),
        _instruction("papa", "doyle").model_dump(mode="json"),
    ]
    payload["created_at"] = "2026-05-14T00:00:00+00:00"
    payload["updated_at"] = "2026-05-14T01:00:00+00:00"
    return payload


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


def _legacy_result(actor_id: str, corpus_id: str) -> ActorRehearsalResult:
    return ActorRehearsalResult(
        actor_id=actor_id,
        source_corpus_id=corpus_id,
        status="legacy_instruction_only",
        post_read_instruction=_instruction(actor_id, corpus_id),
    )


class FakeRehearsalService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.version = 0

    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery:
        self.calls.append(
            {
                "stage": "query",
                "actor": actor,
                "scene": scene,
                "evidence_category_count": evidence_category_count,
            }
        )
        return RehearsalQuery(
            query_id=f"{actor.actor_id}-query",
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            scene_id=scene.scene_id,
            items=[
                RehearsalQueryItem(
                    selected_category="pressure",
                    why_this_category="needed",
                    query=f"{actor.based_on_character} pressure",
                )
            ],
            created_at="2026-05-14T00:00:00+00:00",
        )

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append({"stage": "retrieve", "actor": actor, "top_k": top_k})
        return [
            RetrievedChunk(
                corpus_id=actor.source_corpus_id,
                chunk_id="chunk_00001",
                text="Relevant source text.",
            )
        ]

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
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

    async def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, object] | None = None,
        director_instruction: str = "",
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> TakeResult:
        self.calls.append(
            {
                "actors": actors,
                "instructions": instructions,
                "scene": scene,
                "max_turns": max_turns,
                "director_instruction": director_instruction,
                "actor_llm_settings": actor_llm_settings,
                "on_turn": on_turn,
            }
        )
        turn = ActorTurn(
            raw_reply="ACTION: [none]\nLINE: I will not move it.",
            action="[none]",
            line="I will not move it.",
        )
        result = TakeResult(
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
        if on_turn is not None:
            on_turn(result.recent_dialogue[0])
        return result


class FailingRehearsalService(FakeRehearsalService):
    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
    ) -> ActorRehearsalInstruction:
        if actor.actor_id == "papa":
            raise RuntimeError("post-read failed")
        return await super().generate_post_read_instruction(actor, scene, fragments)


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


def test_create_from_json_file_requires_explicit_phase_and_imports_full_session(
    tmp_path,
):
    service, _, _ = _service(tmp_path)

    session = service.create_from_json_file(
        _write_session_seed(tmp_path, _ready_session_payload()),
        phase="ready",
    )

    assert session.session_id == "session-room"
    assert session.status == "ready"
    assert session.scene.scene_id == "room"
    assert [actor.actor_id for actor in session.actors] == ["fekla", "papa"]
    assert session.default_max_turns == 4
    assert session.rehearsal_top_k == 2
    assert session.rehearsal_evidence_category_count == 4
    assert [
        result.post_read_instruction.instruction_id
        for result in session.rehearsal_results
    ] == ["fekla-instruction", "papa-instruction"]
    assert {result.status for result in session.rehearsal_results} == {
        "legacy_instruction_only"
    }
    assert session.created_at == "2026-05-14T00:00:00+00:00"
    assert session.updated_at == "2026-05-14T01:00:00+00:00"


def test_create_from_json_file_rejects_wrong_phase(tmp_path):
    service, _, _ = _service(tmp_path)

    with pytest.raises(ValueError, match="session status must be ready"):
        service.create_from_json_file(
            _write_session_seed(tmp_path, _session_payload(status="draft")),
            phase="ready",
        )


def test_create_from_json_file_rejects_ready_session_without_complete_rehearsal(
    tmp_path,
):
    payload = _ready_session_payload()
    payload["rehearsal_instructions"] = [
        _instruction("fekla", "chekhov").model_dump(mode="json")
    ]
    service, _, _ = _service(tmp_path)

    with pytest.raises(ValueError, match="one rehearsal result per actor"):
        service.create_from_json_file(
            _write_session_seed(tmp_path, payload),
            phase="ready",
        )


def test_create_from_json_file_rejects_mixed_legacy_and_current_rehearsal_fields(
    tmp_path,
):
    payload = _ready_session_payload()
    payload["rehearsal_results"] = []
    service, _, _ = _service(tmp_path)

    with pytest.raises(ValueError, match="both rehearsal_instructions and"):
        service.create_from_json_file(
            _write_session_seed(tmp_path, payload),
            phase="ready",
        )


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda payload: payload.pop("status"), "status is required"),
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
        service.create_from_json_file(
            _write_session_seed(tmp_path, payload),
            phase="draft",
        )


def test_start_rehearsal_runs_all_actors_replaces_results_and_clears_take(
    tmp_path,
):
    service, rehearsal_service, _ = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path),
        phase="draft",
    )
    session.latest_director_instruction = "old pressure"
    session.latest_take_result = TakeResult(scene_id="old", max_turns=1)

    ready = _run(service.start_rehearsal(session))
    first_ids = [
        result.post_read_instruction.instruction_id
        for result in ready.rehearsal_results
    ]
    ready = _run(service.start_rehearsal(ready))

    assert ready.status == "ready"
    assert [
        call["top_k"]
        for call in rehearsal_service.calls
        if call["stage"] == "retrieve"
    ] == [2, 2, 2, 2]
    assert [
        call["evidence_category_count"]
        for call in rehearsal_service.calls
        if call["stage"] == "query"
    ] == [4, 4, 4, 4]
    assert len(ready.rehearsal_results) == 2
    assert all(result.status == "complete" for result in ready.rehearsal_results)
    assert [
        result.post_read_instruction.instruction_id
        for result in ready.rehearsal_results
    ] != first_ids
    assert ready.latest_take_result is None
    assert ready.latest_director_instruction == ""


class BlockingRehearsalService(FakeRehearsalService):
    def __init__(self) -> None:
        super().__init__()
        self.active_queries = 0
        self.peak_queries = 0
        self.both_started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate_pre_read_query(
        self,
        actor,
        scene,
        *,
        evidence_category_count=None,
    ):
        self.active_queries += 1
        self.peak_queries = max(self.peak_queries, self.active_queries)
        if self.active_queries == 2:
            self.both_started.set()
        await self.release.wait()
        self.active_queries -= 1
        return await super().generate_pre_read_query(
            actor,
            scene,
            evidence_category_count=evidence_category_count,
        )


def test_start_rehearsal_overlaps_actor_pipelines_and_preserves_actor_order(tmp_path):
    async def scenario():
        fake = BlockingRehearsalService()
        service = SessionService(
            rehearsal_service=fake,
            runs_dir=tmp_path / "runs",
        )
        session = service.create_from_json_file(
            _write_session_seed(tmp_path),
            phase="draft",
        )
        task = asyncio.create_task(service.start_rehearsal(session))
        await fake.both_started.wait()
        fake.release.set()
        ready = await task
        return fake, ready

    fake, ready = asyncio.run(scenario())
    assert fake.peak_queries == 2
    assert [result.actor_id for result in ready.rehearsal_results] == [
        "fekla",
        "papa",
    ]


class YieldingRehearsalService(FakeRehearsalService):
    def __init__(self) -> None:
        super().__init__()
        self.active_queries = 0
        self.peak_queries = 0

    async def generate_pre_read_query(
        self,
        actor,
        scene,
        *,
        evidence_category_count=None,
    ):
        self.active_queries += 1
        self.peak_queries = max(self.peak_queries, self.active_queries)
        await asyncio.sleep(0)
        self.active_queries -= 1
        return await super().generate_pre_read_query(
            actor,
            scene,
            evidence_category_count=evidence_category_count,
        )


def test_start_rehearsal_obeys_actor_pipeline_limit(tmp_path):
    fake = YieldingRehearsalService()
    settings = Settings(
        project_root=tmp_path,
        max_concurrent_actor_rehearsals=1,
    )
    service = SessionService(
        settings=settings,
        rehearsal_service=fake,
        runs_dir=tmp_path / "runs",
    )
    session = service.create_from_json_file(
        _write_session_seed(tmp_path),
        phase="draft",
    )

    asyncio.run(service.start_rehearsal(session))

    assert fake.peak_queries == 1


def test_failed_rehearsal_rerun_preserves_previous_results_and_take(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path),
        phase="draft",
    )
    ready = _run(service.start_rehearsal(session))
    ready.latest_director_instruction = "existing pressure"
    ready.latest_take_result = TakeResult(scene_id="room", max_turns=1)
    previous_results = ready.rehearsal_results.copy()
    service.rehearsal_service = FailingRehearsalService()

    with pytest.raises(RuntimeError, match="post-read failed"):
        _run(service.start_rehearsal(ready))

    assert ready.rehearsal_results == previous_results
    assert ready.latest_director_instruction == "existing pressure"
    assert ready.latest_take_result == TakeResult(scene_id="room", max_turns=1)


def test_save_to_json_file_writes_complete_session_object(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path, _ready_session_payload()),
        phase="ready",
    )
    output_path = tmp_path / "saved" / "session.json"

    saved_path = service.save_to_json_file(session, output_path)

    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload == session.model_dump(mode="json")
    assert "rehearsal_instructions" not in payload
    assert "rehearsal_results" in payload
    loaded = service.create_from_json_file(saved_path, phase="ready")
    assert loaded == session


def test_session_load_and_save_logs_safe_summary(tmp_path, caplog):
    service, _, _ = _service(tmp_path)
    source_path = _write_session_seed(tmp_path, _ready_session_payload())

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.session_service"):
        session = service.create_from_json_file(source_path, phase="ready")
        service.save_to_json_file(session, tmp_path / "saved.json")

    assert "session.load session_id=session-room status=ready actors=2" in caplog.text
    assert "session.save session_id=session-room status=ready actors=2" in caplog.text
    assert "Instruction for fekla" not in caplog.text


@pytest.mark.parametrize(
    "status,expected_suffix",
    [
        ("ready", "ready"),
        ("take_completed", "take"),
    ],
)
def test_save_to_json_file_defaults_to_runs_sessions_timestamped_name(
    tmp_path,
    status,
    expected_suffix,
):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path, _ready_session_payload()),
        phase="ready",
    )
    session.status = status

    saved_path = service.save_to_json_file(session)

    assert saved_path.parent == tmp_path / "runs" / "sessions"
    assert re.fullmatch(
        rf"\d{{8}}T\d{{6}}Z_session-room_{expected_suffix}\.json",
        saved_path.name,
    )
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload == session.model_dump(mode="json")


def test_run_take_stores_explicit_director_instruction(tmp_path):
    service, _, take_manager = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path, _ready_session_payload()),
        phase="ready",
    )

    completed = _run(
        service.run_take(
            session,
            director_instruction="raise the stakes without explaining",
            max_turns=3,
        )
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
    assert [
        instruction.instruction_id
        for instruction in take_manager.calls[0]["instructions"]
    ] == ["fekla-instruction", "papa-instruction"]


def test_rehearsal_and_take_logs_exclude_director_instruction(tmp_path, caplog):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path), phase="draft")

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.session_service"):
        ready = _run(service.start_rehearsal(session))
        _run(
            service.run_take(
                ready,
                director_instruction="SECRET DIRECTOR INSTRUCTION",
                max_turns=3,
            )
        )

    assert "rehearsal.start session_id=session-room actors=2 top_k=2" in caplog.text
    assert "rehearsal.end session_id=session-room actors=2 results=2" in caplog.text
    assert "take.start session_id=session-room actors=2 max_turns=3" in caplog.text
    assert "take.end session_id=session-room turns=3" in caplog.text
    assert "SECRET DIRECTOR INSTRUCTION" not in caplog.text


def test_run_take_passes_turn_callback_events_through(tmp_path):
    service, _, take_manager = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path, _ready_session_payload()),
        phase="ready",
    )
    events: list[RecentDialogueEntry] = []

    completed = _run(
        service.run_take(
            session,
            director_instruction="raise the stakes without explaining",
            max_turns=3,
            on_turn=events.append,
        )
    )

    assert take_manager.calls[0]["on_turn"] == events.append
    assert completed.latest_take_result is not None
    assert events == completed.latest_take_result.recent_dialogue
    assert [entry.dialogue_number for entry in events] == [1]
    assert events[0].actor_id == "fekla"
    assert events[0].character_name == "Fekla"
    assert events[0].turn.action == "[none]"
    assert events[0].turn.line == "I will not move it."


def test_run_take_rejects_missing_rehearsal_result_for_actor(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(
        _write_session_seed(tmp_path),
        phase="draft",
    )
    session.rehearsal_results = [_legacy_result("fekla", "chekhov")]

    with pytest.raises(ValueError, match="one rehearsal result per actor"):
        _run(service.run_take(session, director_instruction="try again"))
