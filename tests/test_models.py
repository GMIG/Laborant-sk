from __future__ import annotations

import pytest
from pydantic import ValidationError

from storylab.rag_lab.models import (
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    RecentDialogueEntry,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    SourceReference,
)


def _instruction(
    actor_id: str = "actor-fekla",
    corpus_id: str = "chekhov",
    chunk_id: str = "chunk-1",
) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="Hold the pressure.",
        supporting_sources=[
            SourceReference(
                actor_id=actor_id,
                corpus_id=corpus_id,
                chunk_id=chunk_id,
            )
        ],
        created_at="2026-05-26T00:00:00Z",
    )


def _query() -> RehearsalQuery:
    return RehearsalQuery(
        query_id="query-1",
        actor_id="actor-fekla",
        source_corpus_id="chekhov",
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="test",
                query="Olenka pressure",
            )
        ],
        created_at="2026-05-26T00:00:00Z",
    )


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        corpus_id="chekhov",
        chunk_id="chunk-1",
        text="Source evidence.",
    )


def test_actor_turn_serialization_excludes_proposed_conversation_item():
    turn = ActorTurn(
        raw_reply="ACTION: [none]\nLINE: [silence]",
        action="[none]",
        line="[silence]",
    )

    assert "proposed_conversation_item" not in turn.model_dump(mode="json")


def test_recent_dialogue_entry_serialization_excludes_proposed_conversation_item():
    entry = RecentDialogueEntry(
        dialogue_number=1,
        actor_id="actor-fekla",
        character_name="Fekla",
        turn=ActorTurn(
            raw_reply="ACTION: [none]\nLINE: [silence]",
            action="[none]",
            line="[silence]",
        ),
    )

    assert "proposed_conversation_item" not in entry.model_dump(mode="json")


def test_complete_actor_rehearsal_result_preserves_full_provenance() -> None:
    result = ActorRehearsalResult(
        actor_id="actor-fekla",
        source_corpus_id="chekhov",
        status="complete",
        retrieval_top_k=3,
        evidence_category_count=1,
        pre_read_query=_query(),
        retrieved_chunks=[_chunk()],
        post_read_instruction=_instruction(),
    )

    assert result.pre_read_query == _query()
    assert result.retrieved_chunks == [_chunk()]
    assert result.post_read_instruction.instruction_id == "instruction-1"


def test_complete_actor_rehearsal_result_allows_empty_retrieval_output() -> None:
    result = ActorRehearsalResult(
        actor_id="actor-fekla",
        source_corpus_id="chekhov",
        status="complete",
        retrieval_top_k=3,
        evidence_category_count=1,
        pre_read_query=_query(),
        retrieved_chunks=[],
        post_read_instruction=_instruction().model_copy(
            update={"supporting_sources": []}
        ),
    )

    assert result.retrieved_chunks == []


def test_complete_actor_rehearsal_result_rejects_unpersisted_supporting_source() -> (
    None
):
    with pytest.raises(ValidationError, match="identify a retrieved chunk"):
        ActorRehearsalResult(
            actor_id="actor-fekla",
            source_corpus_id="chekhov",
            status="complete",
            retrieval_top_k=3,
            evidence_category_count=1,
            pre_read_query=_query(),
            retrieved_chunks=[],
            post_read_instruction=_instruction(),
        )


def test_legacy_actor_rehearsal_result_cannot_claim_missing_provenance() -> None:
    with pytest.raises(ValidationError, match="cannot contain retrieval provenance"):
        ActorRehearsalResult(
            actor_id="actor-fekla",
            source_corpus_id="chekhov",
            status="legacy_instruction_only",
            retrieved_chunks=[_chunk()],
            post_read_instruction=_instruction(),
        )
