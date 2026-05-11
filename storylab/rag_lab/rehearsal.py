from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr

from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    RehearsalActorResult,
    RehearsalQuery,
    RehearsalQueryItem,
    RehearsalRun,
    RetrievedChunk,
    Scene,
    SessionState,
    SourceReference,
)
from storylab.rag_lab.run_logger import save_experiment_log


class CorpusRetriever(Protocol):
    def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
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
        f"character_name: {actor.character_name}\n\n"
        "new_scene_premise:\n"
        f"{_scene_text(scene) or 'No scene premise provided.'}\n\n"
        "retrieved_fragments:\n"
        f"{_format_post_read_fragments(fragments)}"
    )


def _chunk_previews(fragments: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "corpus_id": fragment.corpus_id,
            "chunk_id": fragment.chunk_id,
            "score": fragment.score,
            "preview": _normalize_whitespace(fragment.text)[:300],
        }
        for fragment in fragments
    ]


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
        self.query_prompt_path = (
            Path(query_prompt_path)
            if query_prompt_path is not None
            else self.settings.project_root / "prompts" / "rehearsal_pre_read_query.md"
        )
        self.post_read_prompt_path = (
            Path(post_read_prompt_path)
            if post_read_prompt_path is not None
            else self.settings.project_root / "prompts" / "rehearsal_post_read_json.md"
        )
        self.runs_dir = (
            Path(runs_dir) if runs_dir is not None else self.settings.rag_runs_dir
        )

    def generate_pre_read_query(
        self, actor: ActorConfig, scene: Scene
    ) -> RehearsalQuery:
        model = self.settings.rehearsal_pre_read_query_model
        api_key = self.settings.openrouter_api_key
        if not model or not api_key:
            raise RuntimeError("rehearsal pre-read query model unavailable")

        system_prompt = self.query_prompt_path.read_text(encoding="utf-8")
        human_prompt = _pre_read_human_input(
            actor, scene, self.settings.rehearsal_pre_read_query_count
        )

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=self.settings.openrouter_base_url,
            temperature=0,
            max_completion_tokens=self.settings.max_tokens,
        )
        response = chat.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]
        )
        raw_response = str(response.content).strip()
        items = self._parse_query_items(raw_response, actor)
        return self._build_rehearsal_query(
            actor=actor,
            scene=scene,
            items=items,
            raw_response=raw_response,
        )

    def run_rehearsal_phase(
        self, session_state: SessionState, top_k: int = 3
    ) -> RehearsalRun:
        rehearsal_run_id = _new_id("rehearsal")
        created_at = _utc_now()
        actor_results: list[RehearsalActorResult] = []

        for actor in session_state.actors:
            query_plan = self.generate_pre_read_query(actor, session_state.scene)
            fragments = self.retrieve_rehearsal_fragments(actor, query_plan, top_k)
            instruction = self.generate_post_read_instruction(
                actor=actor,
                scene=session_state.scene,
                fragments=fragments,
            )
            actor_results.append(
                RehearsalActorResult(
                    query_plan=query_plan,
                    instruction=instruction,
                    retrieved_chunk_previews=_chunk_previews(fragments),
                )
            )

        run = RehearsalRun(
            rehearsal_run_id=rehearsal_run_id,
            session_id=session_state.session_id,
            status="completed",
            actor_results=actor_results,
            model_names={
                "chat_model": self.settings.chat_model,
                "rehearsal_pre_read_query_model": self.settings.rehearsal_pre_read_query_model,
                "rehearsal_post_read_model": self.settings.rehearsal_post_read_model,
                "embedding_model": self.settings.active_embedding_model,
            },
            created_at=created_at,
            completed_at=_utc_now(),
        )
        log_path = save_experiment_log(
            self._build_log_payload(run), runs_dir=self.runs_dir
        )
        run.log_path = str(log_path)
        session_state.rehearsal_runs.append(run)
        return run

    def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        selected: list[RetrievedChunk] = []
        selected_chunk_ids: set[tuple[str, str]] = set()

        for item in query_plan.items:
            candidates = self.corpus_service.retrieve(
                corpus_id=actor.source_corpus_id,
                query=item.query,
                top_k=top_k,
            )
            for chunk in candidates:
                chunk_key = (chunk.corpus_id, chunk.chunk_id)
                if chunk_key in selected_chunk_ids:
                    continue
                selected.append(chunk)
                selected_chunk_ids.add(chunk_key)
                break

        return selected

    def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
    ) -> ActorRehearsalInstruction:
        model = self.settings.rehearsal_post_read_model
        api_key = self.settings.openrouter_api_key
        if not model or not api_key:
            raise RuntimeError("rehearsal post-read model unavailable")

        system_prompt = self.post_read_prompt_path.read_text(encoding="utf-8")
        human_prompt = _post_read_human_input(actor, scene, fragments)

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=self.settings.openrouter_base_url,
            temperature=self.settings.temperature,
            max_completion_tokens=self.settings.max_tokens,
        )
        response = chat.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]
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
        self, raw_response: str, actor: ActorConfig
    ) -> list[RehearsalQueryItem]:
        payload = self._load_json_object(raw_response)
        raw_items = payload.get("queries")
        if not isinstance(raw_items, list):
            raise ValueError("query response must contain a queries list")
        expected_count = self.settings.rehearsal_pre_read_query_count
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

    @staticmethod
    def _build_log_payload(run: RehearsalRun) -> dict[str, Any]:
        return {
            "run_type": "rehearsal",
            "rehearsal_run": run,
        }
