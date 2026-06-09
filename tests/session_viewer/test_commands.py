from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    CoreSession,
    RecentDialogueEntry,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SourceReference,
    TakeResult,
)
from char_lab_session_viewer.commands import (
    PartialRehearsalState,
    commit_actor_rehearsal_result,
    generate_post_read_instruction,
    generate_pre_read_query,
    retrieve_rehearsal_fragments,
    run_full_rehearsal,
    run_take,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _actors() -> list[ActorConfig]:
    return [
        ActorConfig(
            actor_id="actor-a",
            character_name="Fekla",
            based_on_character="Olenka",
            source_corpus_id="chekhov",
        ),
        ActorConfig(
            actor_id="actor-b",
            character_name="Papa",
            based_on_character="Holmes",
            source_corpus_id="doyle",
        ),
    ]


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="draft",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=_actors(),
        default_max_turns=2,
        rehearsal_top_k=3,
        rehearsal_evidence_category_count=1,
    )


def _query(actor: ActorConfig) -> RehearsalQuery:
    return RehearsalQuery(
        query_id=f"{actor.actor_id}-query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-a",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query=f"{actor.based_on_character} pressure",
            )
        ],
        created_at="2026-06-03T00:00:00+00:00",
    )


def _chunks(actor: ActorConfig) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            corpus_id=actor.source_corpus_id,
            chunk_id="chunk-1",
            text="Source text.",
        )
    ]


def _instruction(actor: ActorConfig) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id=f"{actor.actor_id}-instruction",
        instruction="Use pressure.",
        supporting_sources=[
            SourceReference(
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                chunk_id="chunk-1",
            )
        ],
        created_at="2026-06-03T00:00:00+00:00",
    )


class FakeRehearsalService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.evidence_category_counts: list[int | None] = []

    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery:
        self.calls.append(("query", actor.actor_id))
        self.evidence_category_counts.append(evidence_category_count)
        return _query(actor)

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: object | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(("retrieve", actor.actor_id))
        return _chunks(actor)

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
    ) -> ActorRehearsalInstruction:
        self.calls.append(("post", actor.actor_id))
        return _instruction(actor)


class FakeTakeManager:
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
        entry = RecentDialogueEntry(
            dialogue_number=1,
            actor_id=actors[0].actor_id,
            character_name=actors[0].character_name,
            turn=ActorTurn(raw_reply="Raw", action="", line="Line."),
        )
        if on_turn is not None:
            on_turn(entry)
        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            recent_dialogue=[entry],
        )


def test_stage_commands_fill_partial_rehearsal_state(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    session = _session()
    actor = session.actors[0]
    partial = PartialRehearsalState()

    partial = asyncio.run(generate_pre_read_query(service, session, actor, partial))
    partial = asyncio.run(
        retrieve_rehearsal_fragments(service, actor, partial, top_k=3)
    )
    partial = asyncio.run(
        generate_post_read_instruction(service, session, actor, partial)
    )

    assert partial.pre_read_query == _query(actor)
    assert partial.retrieved_chunks == _chunks(actor)
    assert partial.post_read_instruction == _instruction(actor)
    assert service.calls == [
        ("query", "actor-a"),
        ("retrieve", "actor-a"),
        ("post", "actor-a"),
    ]
    assert service.evidence_category_counts == [1]


def test_retrieve_requires_pre_read_query() -> None:
    with pytest.raises(ValueError, match="pre-read query is required"):
        asyncio.run(
            retrieve_rehearsal_fragments(
                FakeRehearsalService(),
                _actors()[0],
                PartialRehearsalState(),
                top_k=3,
            )
        )


def test_post_read_requires_retrieved_chunks(tmp_path: Path) -> None:
    actor = _actors()[0]
    partial = PartialRehearsalState(pre_read_query=_query(actor))

    with pytest.raises(ValueError, match="retrieved chunks are required"):
        asyncio.run(
            generate_post_read_instruction(
                FakeRehearsalService(),
                _session(),
                actor,
                partial,
            )
        )


def test_commit_actor_rehearsal_result_replaces_selected_actor_and_clears_take() -> (
    None
):
    session = _session()
    actor = session.actors[0]
    session.latest_director_instruction = "old"
    session.latest_take_result = TakeResult(scene_id="scene-a", max_turns=1)
    partial = PartialRehearsalState(
        pre_read_query=_query(actor),
        retrieved_chunks=_chunks(actor),
        post_read_instruction=_instruction(actor),
    )

    updated = commit_actor_rehearsal_result(session, actor.actor_id, partial)

    assert updated is not session
    assert len(updated.rehearsal_results) == 1
    assert updated.rehearsal_results[0].actor_id == "actor-a"
    assert updated.status == "draft"
    assert updated.latest_director_instruction == ""
    assert updated.latest_take_result is None


def test_commit_sets_ready_when_every_actor_has_result() -> None:
    session = _session()
    first = session.actors[0]
    second = session.actors[1]
    session = commit_actor_rehearsal_result(
        session,
        first.actor_id,
        PartialRehearsalState(
            pre_read_query=_query(first),
            retrieved_chunks=_chunks(first),
            post_read_instruction=_instruction(first),
        ),
    )

    updated = commit_actor_rehearsal_result(
        session,
        second.actor_id,
        PartialRehearsalState(
            pre_read_query=_query(second),
            retrieved_chunks=_chunks(second),
            post_read_instruction=_instruction(second),
        ),
    )

    assert updated.status == "ready"
    assert [result.actor_id for result in updated.rehearsal_results] == [
        "actor-a",
        "actor-b",
    ]


def test_commit_rejects_incomplete_partial_state() -> None:
    with pytest.raises(ValueError, match="post-read instruction is required"):
        commit_actor_rehearsal_result(
            _session(),
            "actor-a",
            PartialRehearsalState(
                pre_read_query=_query(_actors()[0]),
                retrieved_chunks=_chunks(_actors()[0]),
            ),
        )


def test_run_full_rehearsal_delegates_to_session_service(tmp_path: Path) -> None:
    session = _session()
    settings = _settings(tmp_path)

    updated = asyncio.run(
        run_full_rehearsal(
            session,
            settings,
            rehearsal_service=FakeRehearsalService(),
            take_manager=FakeTakeManager(),
        )
    )

    assert updated.status == "ready"
    assert len(updated.rehearsal_results) == 2


def test_run_take_delegates_to_session_service(tmp_path: Path) -> None:
    session = _session()
    for actor in session.actors:
        session = commit_actor_rehearsal_result(
            session,
            actor.actor_id,
            PartialRehearsalState(
                pre_read_query=_query(actor),
                retrieved_chunks=_chunks(actor),
                post_read_instruction=_instruction(actor),
            ),
        )
    events: list[RecentDialogueEntry] = []

    updated = asyncio.run(
        run_take(
            session,
            _settings(tmp_path),
            director_instruction="raise pressure",
            max_turns=1,
            on_turn=events.append,
            rehearsal_service=FakeRehearsalService(),
            take_manager=FakeTakeManager(),
        )
    )

    assert updated.status == "take_completed"
    assert updated.latest_director_instruction == "raise pressure"
    assert updated.latest_take_result is not None
    assert events == updated.latest_take_result.recent_dialogue
