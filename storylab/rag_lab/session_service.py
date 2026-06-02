from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from storylab.rag_lab.async_limits import AsyncLimits
from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    CoreSession,
    RecentDialogueEntry,
    RehearsalQuery,
    RetrievedChunk,
    Scene,
    SessionStatus,
    TakeResult,
)
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.runtime_logging import duration_ms
from storylab.rag_lab.take_manager import TakeManager


logger = logging.getLogger(__name__)


class RehearsalRunner(Protocol):
    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery: ...

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]: ...

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
    ) -> ActorRehearsalInstruction: ...


class TakeRunner(Protocol):
    async def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, Any] | None = None,
        director_instruction: str = "",
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> TakeResult: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _filename_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "session"


class SessionService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        rehearsal_service: RehearsalRunner | None = None,
        take_manager: TakeRunner | None = None,
        runs_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.rehearsal_service: RehearsalRunner = (
            rehearsal_service
            if rehearsal_service is not None
            else RehearsalService(settings=self.settings)
        )
        self.take_manager: TakeRunner = (
            take_manager
            if take_manager is not None
            else TakeManager(actor_service=ActorService(settings=self.settings))
        )
        self.runs_dir = (
            Path(runs_dir) if runs_dir is not None else self.settings.runs_dir
        )

    def create_from_json_file(
        self,
        path: Path | str,
        *,
        phase: SessionStatus,
    ) -> CoreSession:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("session file must be a JSON object")
        payload = self._migrate_legacy_rehearsal_payload(payload)
        if "status" not in payload:
            raise ValueError("status is required")
        if "scene" not in payload:
            raise ValueError("scene is required")
        if not payload.get("actors"):
            raise ValueError("at least one actor is required")

        session = CoreSession.model_validate(payload)
        if session.status != phase:
            raise ValueError(f"session status must be {phase}")
        if phase in {"ready", "take_completed"}:
            self._results_by_actor(session)
        logger.info(
            "session.load session_id=%s status=%s actors=%s",
            session.session_id,
            session.status,
            len(session.actors),
        )
        return session

    @staticmethod
    def _migrate_legacy_rehearsal_payload(payload: dict[str, Any]) -> dict[str, Any]:
        has_legacy = "rehearsal_instructions" in payload
        has_results = "rehearsal_results" in payload
        if has_legacy and has_results:
            raise ValueError(
                "session file cannot contain both rehearsal_instructions and "
                "rehearsal_results"
            )
        if not has_legacy:
            return payload

        raw_instructions = payload.get("rehearsal_instructions")
        if not isinstance(raw_instructions, list):
            raise ValueError("rehearsal_instructions must be a list")

        results: list[dict[str, Any]] = []
        for raw_instruction in raw_instructions:
            instruction = ActorRehearsalInstruction.model_validate(raw_instruction)
            source_owners = {
                (source.actor_id, source.corpus_id)
                for source in instruction.supporting_sources
            }
            if len(source_owners) != 1:
                raise ValueError(
                    "legacy rehearsal instruction must preserve exactly one "
                    "actor and source corpus"
                )
            actor_id, corpus_id = next(iter(source_owners))
            result = ActorRehearsalResult(
                actor_id=actor_id,
                source_corpus_id=corpus_id,
                status="legacy_instruction_only",
                post_read_instruction=instruction,
            )
            results.append(result.model_dump(mode="json"))

        migrated = dict(payload)
        migrated.pop("rehearsal_instructions")
        migrated["rehearsal_results"] = results
        return migrated

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path:
        output_path = (
            Path(path) if path is not None else self._default_save_path(session)
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                session.model_dump(mode="json"),
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        logger.info(
            "session.save session_id=%s status=%s actors=%s",
            session.session_id,
            session.status,
            len(session.actors),
        )
        return output_path

    def _default_save_path(self, session: CoreSession) -> Path:
        suffix = "take" if session.status == "take_completed" else session.status
        filename = (
            f"{_filename_timestamp()}_"
            f"{_filename_part(session.session_id)}_"
            f"{suffix}.json"
        )
        return self.runs_dir / "sessions" / filename

    async def _rehearse_actor(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        top_k: int,
        evidence_category_count: int,
        limits: AsyncLimits,
    ) -> ActorRehearsalResult:
        async with limits.actor_rehearsals:
            query_plan = await self.rehearsal_service.generate_pre_read_query(
                actor,
                scene,
                evidence_category_count=evidence_category_count,
            )
            fragments = await self.rehearsal_service.retrieve_rehearsal_fragments(
                actor,
                query_plan,
                top_k=top_k,
                limits=limits,
            )
            instruction = await self.rehearsal_service.generate_post_read_instruction(
                actor,
                scene,
                fragments,
            )
        return ActorRehearsalResult(
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            status="complete",
            retrieval_top_k=top_k,
            evidence_category_count=evidence_category_count,
            pre_read_query=query_plan,
            retrieved_chunks=fragments,
            post_read_instruction=instruction,
        )

    async def start_rehearsal(self, session: CoreSession) -> CoreSession:
        effective_top_k = (
            session.rehearsal_top_k
            if session.rehearsal_top_k is not None
            else self.settings.rehearsal_retrieval_top_k
        )
        effective_evidence_category_count = (
            session.rehearsal_evidence_category_count
            if session.rehearsal_evidence_category_count is not None
            else self.settings.rehearsal_pre_read_query_count
        )
        if effective_top_k <= 0:
            raise ValueError("rehearsal_top_k must be greater than zero")
        if effective_evidence_category_count <= 0:
            raise ValueError(
                "rehearsal_evidence_category_count must be greater than zero"
            )

        started_at = perf_counter()
        logger.info(
            "rehearsal.start session_id=%s actors=%s top_k=%s evidence_categories=%s",
            session.session_id,
            len(session.actors),
            effective_top_k,
            effective_evidence_category_count,
        )
        limits = AsyncLimits.from_settings(self.settings)
        try:
            results = list(
                await asyncio.gather(
                    *(
                        self._rehearse_actor(
                            actor,
                            session.scene,
                            top_k=effective_top_k,
                            evidence_category_count=effective_evidence_category_count,
                            limits=limits,
                        )
                        for actor in session.actors
                    )
                )
            )
        except Exception as exc:
            logger.warning(
                "rehearsal.error session_id=%s error=%s duration_ms=%s",
                session.session_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise

        session.rehearsal_results = results
        self._clear_latest_take(session)
        session.status = "ready"
        session.updated_at = _utc_now()
        logger.info(
            "rehearsal.end session_id=%s actors=%s results=%s duration_ms=%s",
            session.session_id,
            len(session.actors),
            len(results),
            duration_ms(started_at),
        )
        return session

    async def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> CoreSession:
        results_by_actor = self._results_by_actor(session)
        instructions = [
            results_by_actor[actor.actor_id].post_read_instruction
            for actor in session.actors
        ]
        resolved_max_turns = (
            max_turns if max_turns is not None else session.default_max_turns
        )
        if resolved_max_turns is None or resolved_max_turns <= 0:
            raise ValueError("max_turns must be greater than zero")

        started_at = perf_counter()
        logger.info(
            "take.start session_id=%s actors=%s max_turns=%s",
            session.session_id,
            len(session.actors),
            resolved_max_turns,
        )
        actor_llm_settings = {
            actor.actor_id: actor.llm_settings
            for actor in session.actors
            if actor.llm_settings is not None
        }
        try:
            take_result = await self.take_manager.run_take(
                actors=session.actors,
                instructions=instructions,
                scene=session.scene,
                max_turns=resolved_max_turns,
                actor_llm_settings=actor_llm_settings,
                director_instruction=director_instruction,
                on_turn=on_turn,
            )
        except Exception as exc:
            logger.warning(
                "take.error session_id=%s error=%s duration_ms=%s",
                session.session_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise
        session.latest_take_result = take_result
        session.latest_director_instruction = director_instruction
        session.status = "take_completed"
        session.updated_at = _utc_now()
        logger.info(
            "take.end session_id=%s turns=%s duration_ms=%s",
            session.session_id,
            take_result.max_turns,
            duration_ms(started_at),
        )
        return session

    @staticmethod
    def _clear_latest_take(session: CoreSession) -> None:
        session.latest_take_result = None
        session.latest_director_instruction = ""

    def _results_by_actor(
        self,
        session: CoreSession,
    ) -> dict[str, ActorRehearsalResult]:
        if len(session.rehearsal_results) != len(session.actors):
            raise ValueError("one rehearsal result per actor is required")
        results_by_actor: dict[str, ActorRehearsalResult] = {}
        for result in session.rehearsal_results:
            if result.actor_id in results_by_actor:
                raise ValueError("one rehearsal result per actor is required")
            results_by_actor[result.actor_id] = result

        actors_by_id = {actor.actor_id: actor for actor in session.actors}
        if set(results_by_actor) != set(actors_by_id):
            raise ValueError("one rehearsal result per actor is required")
        for actor_id, result in results_by_actor.items():
            actor = actors_by_id[actor_id]
            if result.source_corpus_id != actor.source_corpus_id:
                raise ValueError(
                    "rehearsal result source corpus must match actor source corpus"
                )
            if (
                result.pre_read_query is not None
                and result.pre_read_query.scene_id != session.scene.scene_id
            ):
                raise ValueError(
                    "rehearsal result pre-read query scene must match session scene"
                )
        return results_by_actor
