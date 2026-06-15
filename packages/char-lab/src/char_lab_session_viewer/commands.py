from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    CoreSession,
    RecentDialogueEntry,
    RehearsalQuery,
    RetrievedChunk,
)
from char_lab.services.actor import ActorService
from char_lab.services.rehearsal import RehearsalService
from char_lab.services.session import SessionService
from char_lab.services.take import TakeManager


@dataclass
class PartialRehearsalState:
    pre_read_query: RehearsalQuery | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    post_read_instruction: ActorRehearsalInstruction | None = None
    retrieval_top_k: int | None = None
    evidence_category_count: int | None = None
    error: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def actor_by_id(session: CoreSession, actor_id: str) -> ActorConfig:
    for actor in session.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"unknown actor_id: {actor_id}")


async def generate_pre_read_query(
    rehearsal_service: Any,
    session: CoreSession,
    actor: ActorConfig,
    partial: PartialRehearsalState,
) -> PartialRehearsalState:
    evidence_count = session.rehearsal_evidence_category_count
    query = await rehearsal_service.generate_pre_read_query(
        actor,
        session.scene,
        evidence_category_count=evidence_count,
    )
    return PartialRehearsalState(
        pre_read_query=query,
        evidence_category_count=evidence_count or len(query.items),
    )


async def retrieve_rehearsal_fragments(
    rehearsal_service: Any,
    actor: ActorConfig,
    partial: PartialRehearsalState,
    *,
    top_k: int | None,
) -> PartialRehearsalState:
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before retrieval")
    chunks = await rehearsal_service.retrieve_rehearsal_fragments(
        actor,
        partial.pre_read_query,
        top_k=top_k,
    )
    return PartialRehearsalState(
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=chunks,
        retrieval_top_k=top_k or len(chunks),
        evidence_category_count=partial.evidence_category_count,
    )


async def generate_post_read_instruction(
    rehearsal_service: Any,
    session: CoreSession,
    actor: ActorConfig,
    partial: PartialRehearsalState,
) -> PartialRehearsalState:
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before post-read instruction")
    if not partial.retrieved_chunks:
        raise ValueError("retrieved chunks are required before post-read instruction")
    instruction = await rehearsal_service.generate_post_read_instruction(
        actor,
        session.scene,
        partial.retrieved_chunks,
    )
    return PartialRehearsalState(
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=partial.retrieved_chunks,
        post_read_instruction=instruction,
        retrieval_top_k=partial.retrieval_top_k,
        evidence_category_count=partial.evidence_category_count,
    )


def commit_actor_rehearsal_result(
    session: CoreSession,
    actor_id: str,
    partial: PartialRehearsalState,
) -> CoreSession:
    actor = actor_by_id(session, actor_id)
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before commit")
    if not partial.retrieved_chunks:
        raise ValueError("retrieved chunks are required before commit")
    if partial.post_read_instruction is None:
        raise ValueError("post-read instruction is required before commit")

    new_result = ActorRehearsalResult(
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        status="complete",
        retrieval_top_k=partial.retrieval_top_k
        or session.rehearsal_top_k
        or len(partial.retrieved_chunks),
        evidence_category_count=partial.evidence_category_count
        or session.rehearsal_evidence_category_count
        or len(partial.pre_read_query.items),
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=partial.retrieved_chunks,
        post_read_instruction=partial.post_read_instruction,
    )
    remaining = [
        result for result in session.rehearsal_results if result.actor_id != actor_id
    ]
    actor_order = {actor.actor_id: index for index, actor in enumerate(session.actors)}
    results = sorted(
        [*remaining, new_result],
        key=lambda result: actor_order.get(result.actor_id, len(actor_order)),
    )
    status = "ready" if len(results) == len(session.actors) else "draft"
    return session.model_copy(
        update={
            "rehearsal_results": results,
            "status": status,
            "latest_take_result": None,
            "latest_director_instruction": "",
            "updated_at": _utc_now(),
        },
        deep=True,
    )


async def run_full_rehearsal(
    session: CoreSession,
    settings: Settings,
    *,
    rehearsal_service: Any | None = None,
    take_manager: Any | None = None,
) -> CoreSession:
    service = SessionService(
        settings=settings,
        rehearsal_service=rehearsal_service,
        take_manager=take_manager,
    )
    return await service.start_rehearsal(session.model_copy(deep=True))


async def run_take(
    session: CoreSession,
    settings: Settings,
    *,
    director_instruction: str,
    max_turns: int | None,
    on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    rehearsal_service: Any | None = None,
    take_manager: Any | None = None,
) -> CoreSession:
    service = SessionService(
        settings=settings,
        rehearsal_service=rehearsal_service,
        take_manager=take_manager
        if take_manager is not None
        else TakeManager(actor_service=ActorService(settings=settings)),
    )
    return await service.run_take(
        session.model_copy(deep=True),
        director_instruction=director_instruction,
        max_turns=max_turns,
        on_turn=on_turn,
    )


def build_rehearsal_service(settings: Settings) -> RehearsalService:
    return RehearsalService(settings=settings)
