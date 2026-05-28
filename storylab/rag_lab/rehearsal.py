from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from storylab.rag_lab.async_limits import AsyncLimits
from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.llm_client import build_chat_openai_kwargs
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SourceReference,
)
from storylab.rag_lab.runtime_logging import duration_ms, invocation_config


logger = logging.getLogger(__name__)


class CorpusRetriever(Protocol):
    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _scene_text(scene: Scene) -> str:
    parts = [
        scene.premise,
        scene.description,
        scene.stage_description,
        scene.surroundings,
        (
            f"Conversation item: {scene.initial_conversation_item}"
            if scene.initial_conversation_item
            else None
        ),
        f"Constraints: {'; '.join(scene.constraints)}" if scene.constraints else None,
    ]
    return "\n".join(part.strip() for part in parts if part and part.strip())


def _pre_read_human_input(
    actor: ActorConfig, scene: Scene, evidence_category_count: int
) -> str:
    return (
        f"based_on_character_name: {actor.based_on_character}\n\n"
        f"scene_character_name: {actor.character_name}\n\n"
        f"evidence_category_count: {evidence_category_count}\n\n"
        "new_scene_premise:\n"
        f"{_scene_text(scene) or 'No scene premise provided.'}"
    )


def _source_references(
    actor: ActorConfig, fragments: list[RetrievedChunk]
) -> list[SourceReference]:
    return [
        SourceReference(
            actor_id=actor.actor_id,
            corpus_id=fragment.corpus_id,
            chunk_id=fragment.chunk_id,
        )
        for fragment in fragments
    ]


def _format_post_read_fragments(fragments: list[RetrievedChunk], max_chars: int = 900) -> str:
    formatted: list[str] = []
    for fragment in fragments:
        text = _normalize_whitespace(fragment.text)
        formatted.append(text[:max_chars])
    return "\n\n".join(formatted) or "No retrieved fragments."


def _post_read_human_input(
    actor: ActorConfig, scene: Scene, fragments: list[RetrievedChunk]
) -> str:
    return (
        f"character_name: {actor.based_on_character}\n\n"
        "new_scene_premise:\n"
        f"{_scene_text(scene) or 'No scene premise provided.'}\n\n"
        "retrieved_fragments:\n"
        f"{_format_post_read_fragments(fragments)}"
    )


class RehearsalService:
    def __init__(
        self,
        corpus_service: CorpusRetriever | None = None,
        settings: Settings | None = None,
        query_prompt_path: Path | str | None = None,
        post_read_prompt_path: Path | str | None = None,
        runs_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.corpus_service = corpus_service or CorpusService(settings=self.settings)
        self._query_llm_override = (
            LLMSettings(prompt_path=Path(query_prompt_path))
            if query_prompt_path is not None
            else None
        )
        self._post_read_llm_override = (
            LLMSettings(prompt_path=Path(post_read_prompt_path))
            if post_read_prompt_path is not None
            else None
        )
        self.runs_dir = (
            Path(runs_dir) if runs_dir is not None else self.settings.rag_runs_dir
        )

    def resolve_pre_read_llm_settings(
        self, llm_settings: LLMSettings | None = None
    ) -> LLMSettings:
        return merge_llm_settings(
            self.settings.rehearsal_pre_read,
            self._query_llm_override,
            llm_settings,
        )

    def resolve_post_read_llm_settings(
        self, llm_settings: LLMSettings | None = None
    ) -> LLMSettings:
        return merge_llm_settings(
            self.settings.rehearsal_post_read,
            self._post_read_llm_override,
            llm_settings,
        )

    @property
    def query_prompt_path(self) -> Path:
        prompt_path = self.resolve_pre_read_llm_settings().prompt_path
        if prompt_path is None:
            raise RuntimeError("rehearsal pre-read prompt path unavailable")
        return prompt_path

    @property
    def post_read_prompt_path(self) -> Path:
        prompt_path = self.resolve_post_read_llm_settings().prompt_path
        if prompt_path is None:
            raise RuntimeError("rehearsal post-read prompt path unavailable")
        return prompt_path

    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        llm_settings: LLMSettings | None = None,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery:
        effective_llm = self.resolve_pre_read_llm_settings(llm_settings)
        if not effective_llm.model or not self.settings.openrouter_api_key:
            raise RuntimeError("rehearsal pre-read query model unavailable")
        if effective_llm.prompt_path is None:
            raise RuntimeError("rehearsal pre-read prompt path unavailable")
        resolved_evidence_category_count = (
            self.settings.rehearsal_pre_read_query_count
            if evidence_category_count is None
            else evidence_category_count
        )
        if resolved_evidence_category_count <= 0:
            raise ValueError("evidence_category_count must be greater than zero")

        system_prompt = effective_llm.prompt_path.read_text(encoding="utf-8")
        human_prompt = _pre_read_human_input(
            actor, scene, resolved_evidence_category_count
        )

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=effective_llm,
            )
        )
        response = await chat.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ],
            config=invocation_config(
                phase="rehearsal_pre_read",
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                provider="openrouter",
                model=effective_llm.model,
            ),
        )
        raw_response = str(response.content).strip()
        items = self._parse_query_items(
            raw_response,
            actor,
            resolved_evidence_category_count,
        )
        return self._build_rehearsal_query(
            actor=actor,
            scene=scene,
            items=items,
            raw_response=raw_response,
        )

    async def run_read_rehearsal(
        self, actor: ActorConfig, scene: Scene
    ) -> ActorRehearsalInstruction:
        limits = AsyncLimits.from_settings(self.settings)
        query_plan = await self.generate_pre_read_query(actor, scene)
        fragments = await self.retrieve_rehearsal_fragments(
            actor,
            query_plan,
            limits=limits,
        )
        return await self.generate_post_read_instruction(
            actor=actor,
            scene=scene,
            fragments=fragments,
        )

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        active_limits = limits or AsyncLimits.from_settings(self.settings)
        resolved_top_k = (
            self.settings.rehearsal_retrieval_top_k if top_k is None else top_k
        )
        started_at = perf_counter()
        selected: list[RetrievedChunk] = []
        selected_chunk_ids: set[tuple[str, str]] = set()
        try:
            candidate_lists = await asyncio.gather(
                *(
                    self.corpus_service.retrieve(
                        corpus_id=actor.source_corpus_id,
                        query=item.query,
                        top_k=resolved_top_k,
                        limits=active_limits,
                    )
                    for item in query_plan.items
                )
            )
            for candidates in candidate_lists:
                for chunk in candidates:
                    chunk_key = (chunk.corpus_id, chunk.chunk_id)
                    if chunk_key in selected_chunk_ids:
                        continue
                    selected.append(chunk)
                    selected_chunk_ids.add(chunk_key)
                    break
        except Exception as exc:
            logger.warning(
                "retrieval.error actor_id=%s corpus_id=%s error=%s message=%r "
                "duration_ms=%s",
                actor.actor_id,
                actor.source_corpus_id,
                type(exc).__name__,
                str(exc),
                duration_ms(started_at),
            )
            raise
        logger.info(
            "retrieval.end actor_id=%s corpus_id=%s query_count=%s top_k=%s "
            "selected_chunks=%s duration_ms=%s",
            actor.actor_id,
            actor.source_corpus_id,
            len(query_plan.items),
            resolved_top_k,
            len(selected),
            duration_ms(started_at),
        )
        return selected

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
        llm_settings: LLMSettings | None = None,
    ) -> ActorRehearsalInstruction:
        effective_llm = self.resolve_post_read_llm_settings(llm_settings)
        if not effective_llm.model or not self.settings.openrouter_api_key:
            raise RuntimeError("rehearsal post-read model unavailable")
        if effective_llm.prompt_path is None:
            raise RuntimeError("rehearsal post-read prompt path unavailable")

        system_prompt = effective_llm.prompt_path.read_text(encoding="utf-8")
        human_prompt = _post_read_human_input(actor, scene, fragments)

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=self.settings,
                llm_settings=effective_llm,
            )
        )
        response = await chat.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ],
            config=invocation_config(
                phase="rehearsal_post_read",
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                provider="openrouter",
                model=effective_llm.model,
            ),
        )
        raw_response = str(response.content).strip()
        instruction = self._remove_source_echoes(raw_response.strip(), fragments)
        if not instruction:
            raise ValueError("post-read instruction was empty after cleanup")
        return ActorRehearsalInstruction(
            instruction_id=_new_id("instruction"),
            instruction=instruction,
            supporting_sources=_source_references(actor, fragments),
            created_at=_utc_now(),
            raw_response=raw_response,
        )

    def _parse_query_items(
        self,
        raw_response: str,
        actor: ActorConfig,
        evidence_category_count: int,
    ) -> list[RehearsalQueryItem]:
        payload = self._load_json_object(raw_response)
        raw_items = payload.get("queries")
        if not isinstance(raw_items, list):
            raise ValueError("query response must contain a queries list")
        expected_count = evidence_category_count
        if len(raw_items) != expected_count:
            raise ValueError(
                f"query response must contain exactly {expected_count} queries"
            )

        items = [RehearsalQueryItem.model_validate(item) for item in raw_items]
        actor_name = actor.based_on_character.lower()
        missing_actor = [
            item.query for item in items if actor_name not in item.query.lower()
        ]
        if missing_actor:
            raise ValueError(
                "every rehearsal query must include based_on_character_name"
            )
        return items

    @staticmethod
    def _load_json_object(raw_response: str) -> dict[str, Any]:
        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw_response, flags=re.DOTALL)
            if not match:
                raise
            payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("query response must be a JSON object")
        return payload

    @staticmethod
    def _build_rehearsal_query(
        actor: ActorConfig,
        scene: Scene,
        items: list[RehearsalQueryItem],
        raw_response: str | None = None,
    ) -> RehearsalQuery:
        return RehearsalQuery(
            query_id=_new_id("query"),
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            scene_id=scene.scene_id,
            items=items,
            raw_response=raw_response,
            created_at=_utc_now(),
        )

    @staticmethod
    def _remove_source_echoes(text: str, fragments: list[RetrievedChunk]) -> str:
        cleaned = text
        for fragment in fragments:
            fragment_text = _normalize_whitespace(fragment.text)
            if len(fragment_text) >= 80 and fragment_text in cleaned:
                cleaned = cleaned.replace(fragment_text, "[source wording omitted]")
        return _normalize_whitespace(cleaned)
