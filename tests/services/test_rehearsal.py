from __future__ import annotations

import asyncio
import logging
import json
from pathlib import Path
from typing import Any, cast

import pytest

from char_lab.async_limits import AsyncLimits
from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SourceReference,
)
from char_lab.services.rehearsal import RehearsalService


def _run(coro):
    return asyncio.run(coro)


class FakeCorpusService:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.corpora = {
            "corpus-a": (
                "Anna speaks with restraint when exposed to pressure. "
                "Her attachments, shame, and social fear shape what she avoids saying directly."
            ),
            "corpus-b": (
                "Vronsky presses forward with confidence but changes tactics when resisted. "
                "His pride and need for recognition shape the pressure he brings into a room."
            ),
        }

    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, object] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "corpus_id": corpus_id,
                "query": query,
                "top_k": top_k,
                "filters": filters,
            }
        )
        return [
            RetrievedChunk(
                corpus_id=corpus_id,
                chunk_id="chunk_00001",
                text=self.corpora[corpus_id],
                score=0.1,
                metadata={
                    "corpus_id": corpus_id,
                    "chunk_id": "chunk_00001",
                },
            )
        ]


class DuplicateCorpusService:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.chunks = {
            "chunk-a": RetrievedChunk(
                corpus_id="corpus-a",
                chunk_id="chunk-a",
                text="First chunk.",
            ),
            "chunk-b": RetrievedChunk(
                corpus_id="corpus-a",
                chunk_id="chunk-b",
                text="Second chunk.",
            ),
            "chunk-c": RetrievedChunk(
                corpus_id="corpus-a",
                chunk_id="chunk-c",
                text="Third chunk.",
            ),
        }
        self.results = {
            "query one": [self.chunks["chunk-a"]],
            "query two": [self.chunks["chunk-a"], self.chunks["chunk-b"]],
            "query three": [self.chunks["chunk-b"], self.chunks["chunk-c"]],
            "query four": [
                self.chunks["chunk-a"],
                self.chunks["chunk-b"],
                self.chunks["chunk-c"],
            ],
        }

    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, object] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "corpus_id": corpus_id,
                "query": query,
                "top_k": top_k,
                "filters": filters,
            }
        )
        return self.results[query]


def _settings(
    tmp_path: Path,
    query_count: int = 3,
    *,
    pre_read_model: str | None = None,
    post_read_model: str | None = None,
    retrieval_top_k: int = 3,
) -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key" if pre_read_model or post_read_model else None,
        rehearsal_pre_read=LLMSettings(
            model=pre_read_model,
            temperature=0,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
        ),
        rehearsal_post_read=LLMSettings(
            model=post_read_model,
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_post_read_json.md",
        ),
        rehearsal_pre_read_query_count=query_count,
        rehearsal_retrieval_top_k=retrieval_top_k,
    )


def _scene() -> Scene:
    return Scene(
        scene_id="scene-1",
        description="A private room after a public slight.",
        stage_description="A quiet room with a closed door.",
        premise="Anna and Vronsky must speak politely while avoiding direct confession.",
        initial_conversation_item="an unanswered letter",
        constraints=["Do not let either actor explain the source."],
    )


def _write_prompt(path: Path) -> Path:
    path.write_text("SYSTEM PROMPT", encoding="utf-8")
    return path


def _query_response(actor_name: str, count: int = 3) -> str:
    categories = [
        "relationships",
        "objective_or_need",
        "obstacle_or_pressure",
        "given_circumstances",
    ]
    return json.dumps(
        {
            "queries": [
                {
                    "selected_category": categories[index],
                    "why_this_category": f"reason {index}",
                    "query": f"{actor_name} {categories[index]} pressure",
                }
                for index in range(count)
            ]
        }
    )


def _fake_openrouter_kwargs(llm_settings: LLMSettings) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "model": llm_settings.model,
        "temperature": llm_settings.temperature,
        "max_completion_tokens": llm_settings.max_tokens,
    }
    if llm_settings.reasoning is not None:
        kwargs["reasoning"] = llm_settings.reasoning
    return kwargs


def _install_rehearsal_chat_model(
    monkeypatch: pytest.MonkeyPatch,
    chat_cls: type[Any],
) -> None:
    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> object:
        return chat_cls(**_fake_openrouter_kwargs(llm_settings))

    monkeypatch.setattr(
        "char_lab.services.rehearsal.build_chat_model",
        fake_build_chat_model,
    )


def _install_rehearsal_chat(monkeypatch) -> None:
    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.model = kwargs["model"]

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            message_list = cast(list[Any], messages)
            human_content = str(message_list[1].content)

            class Response:
                content = ""

            if self.model == "query-model":
                actor_name = (
                    "Vronsky"
                    if "based_on_character_name: Vronsky" in human_content
                    else "Anna"
                )
                Response.content = _query_response(actor_name)
                return Response()

            Response.content = (
                "1. Lived past\n"
                "Use the old pressure.\n"
                "2. Objective\n"
                "You are trying to stay composed.\n"
                "3. Obstacle\n"
                "The room presses back.\n"
                "4. Actions\n"
                "Hold, deflect, test, soften.\n"
                "5. Do not play\n"
                "Do not quote."
            )
            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)


def test_pre_read_query_requires_configured_model(tmp_path):
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path),
        query_prompt_path=_write_prompt(tmp_path / "pre_read.md"),
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    with pytest.raises(RuntimeError, match="pre-read query model unavailable"):
        _run(service.generate_pre_read_query(actor, _scene()))


def test_pre_read_query_uses_configured_query_count(tmp_path, monkeypatch):
    raw_response = _query_response("Anna", count=4)

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            class Response:
                content = raw_response

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path, query_count=4, pre_read_model="query-model"),
        query_prompt_path=_write_prompt(tmp_path / "pre_read.md"),
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Performer Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    query_plan = _run(service.generate_pre_read_query(actor, _scene()))

    assert len(query_plan.items) == 4
    assert query_plan.source_corpus_id == "corpus-a"
    assert all("Anna" in item.query for item in query_plan.items)
    assert all("Performer Anna" not in item.query for item in query_plan.items)
    assert [item.selected_category for item in query_plan.items] == [
        "relationships",
        "objective_or_need",
        "obstacle_or_pressure",
        "given_circumstances",
    ]
    assert RehearsalQuery.model_validate(query_plan.model_dump()) == query_plan


def test_pre_read_llm_uses_configured_query_count(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}
    raw_response = json.dumps(
        {
            "queries": [
                {
                    "selected_category": "relationships",
                    "why_this_category": "first",
                    "query": "Anna relationships attachment conflict",
                },
                {
                    "selected_category": "objective_or_need",
                    "why_this_category": "second",
                    "query": "Anna wants needs protects",
                },
            ]
        }
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config

            class Response:
                content = raw_response

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)
    prompt_path = tmp_path / "pre_read.md"
    prompt_path.write_text("SYSTEM PROMPT", encoding="utf-8")
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=Settings(
            project_root=tmp_path,
            corpora_dir=tmp_path / "corpora",
            runs_dir=tmp_path / "runs",
            openrouter_api_key="test-key",
            rehearsal_pre_read=LLMSettings(
                model="query-model",
                temperature=0,
                max_tokens=800,
                prompt_path=prompt_path,
            ),
            rehearsal_pre_read_query_count=2,
        ),
        query_prompt_path=prompt_path,
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Actor One",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    query_plan = _run(service.generate_pre_read_query(actor, _scene()))

    messages = cast(list[Any], captured["messages"])
    assert len(query_plan.items) == 2
    assert "based_on_character_name: Anna" in messages[1].content
    assert "scene_character_name: Actor One" in messages[1].content
    assert "character_name:" not in str(messages[1].content).splitlines()
    assert "evidence_category_count: 2" in messages[1].content
    assert captured["kwargs"]["model"] == "query-model"
    assert query_plan.raw_response == raw_response
    assert cast(dict[str, Any], captured["config"])["metadata"] == {
        "phase": "rehearsal_pre_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "query-model",
    }


def test_pre_read_query_builds_chat_model_through_dispatcher(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}
    raw_response = json.dumps(
        {
            "queries": [
                {
                    "selected_category": "relationships",
                    "why_this_category": "first",
                    "query": "Anna relationships attachment conflict",
                }
            ]
        }
    )

    class FakeChat:
        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config

            class Response:
                content = raw_response

            return Response()

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> FakeChat:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr(
        "char_lab.services.rehearsal.build_chat_model",
        fake_build_chat_model,
    )
    prompt_path = tmp_path / "pre_read.md"
    prompt_path.write_text("SYSTEM PROMPT", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_pre_read=LLMSettings(
            model="query-model",
            temperature=0,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
        rehearsal_pre_read_query_count=1,
    )
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=settings,
        query_prompt_path=prompt_path,
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Performer Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    query_plan = _run(service.generate_pre_read_query(actor, _scene()))

    assert query_plan.items[0].query == "Anna relationships attachment conflict"
    assert captured["settings"] is settings
    assert captured["llm_settings"] == LLMSettings(
        model="query-model",
        temperature=0,
        max_tokens=800,
        prompt_path=prompt_path,
    )


def test_pre_read_llm_uses_explicit_evidence_category_count(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}
    raw_response = _query_response("Anna", count=1)

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = raw_response

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path, query_count=4, pre_read_model="query-model"),
        query_prompt_path=_write_prompt(tmp_path / "pre_read.md"),
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Performer Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    query_plan = _run(
        service.generate_pre_read_query(
            actor,
            _scene(),
            evidence_category_count=1,
        )
    )

    messages = cast(list[Any], captured["messages"])
    assert len(query_plan.items) == 1
    assert "evidence_category_count: 1" in messages[1].content


def test_pre_read_uses_effective_llm_settings_and_reasoning(tmp_path, monkeypatch):
    prompt_path = tmp_path / "prompts" / "pre_constructor.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("STALE PRE PROMPT", encoding="utf-8")
    captured: dict[str, Any] = {}

    class FakeChat:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = (
                    '{"queries": ['
                    '{"selected_category": "voice", '
                    '"why_this_category": "needed", '
                    '"query": "Olenka voice pressure"}'
                    "]}"
                )

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChat)
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        rehearsal_pre_read=LLMSettings(
            model="default-pre-model",
            temperature=0,
            max_tokens=100,
            prompt_path=tmp_path / "prompts" / "pre_default.md",
        ),
        rehearsal_pre_read_query_count=1,
    )
    actor = ActorConfig(
        actor_id="actor-1",
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus-1",
    )
    scene = Scene(scene_id="scene-1", premise="A room must be cleared.")
    service = RehearsalService(
        settings=settings,
        corpus_service=FakeCorpusService(),
        query_prompt_path=prompt_path,
    )
    prompt_path.write_text("CONSTRUCTOR PRE PROMPT", encoding="utf-8")

    _run(
        service.generate_pre_read_query(
            actor,
            scene,
            llm_settings=LLMSettings(
                model="override-pre-model",
                max_tokens=123,
                reasoning={"effort": "low"},
            ),
        )
    )

    messages = cast(list[Any], captured["messages"])
    assert captured["kwargs"]["model"] == "override-pre-model"
    assert captured["kwargs"]["temperature"] == 0
    assert captured["kwargs"]["max_completion_tokens"] == 123
    assert captured["kwargs"]["reasoning"] == {"effort": "low"}
    assert messages[0].content == "CONSTRUCTOR PRE PROMPT"


def test_pre_read_llm_count_mismatch_raises(tmp_path, monkeypatch):
    raw_response = json.dumps(
        {
            "queries": [
                {
                    "selected_category": "relationships",
                    "why_this_category": "first",
                    "query": "Anna relationships attachment conflict",
                }
            ]
        }
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            class Response:
                content = raw_response

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)
    prompt_path = tmp_path / "pre_read.md"
    prompt_path.write_text("SYSTEM PROMPT", encoding="utf-8")
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=Settings(
            project_root=tmp_path,
            corpora_dir=tmp_path / "corpora",
            runs_dir=tmp_path / "runs",
            openrouter_api_key="test-key",
            rehearsal_pre_read=LLMSettings(
                model="query-model",
                temperature=0,
                max_tokens=800,
                prompt_path=prompt_path,
            ),
            rehearsal_pre_read_query_count=2,
        ),
        query_prompt_path=prompt_path,
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Actor One",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )

    with pytest.raises(
        ValueError, match="query response must contain exactly 2 queries"
    ):
        _run(service.generate_pre_read_query(actor, _scene()))


def test_run_read_rehearsal_retrieves_only_the_passed_actor(tmp_path, monkeypatch):
    _install_rehearsal_chat(monkeypatch)
    fake_corpus_service = FakeCorpusService()
    service = RehearsalService(
        corpus_service=fake_corpus_service,
        settings=_settings(
            tmp_path,
            pre_read_model="query-model",
            post_read_model="post-model",
            retrieval_top_k=2,
        ),
        query_prompt_path=_write_prompt(tmp_path / "pre_read.md"),
        post_read_prompt_path=_write_prompt(tmp_path / "post_read.md"),
        runs_dir=tmp_path / "runs",
    )
    scene = _scene()
    actors = [
        ActorConfig(
            actor_id="actor-anna",
            character_name="Anna",
            based_on_character="Anna",
            source_corpus_id="corpus-a",
        ),
        ActorConfig(
            actor_id="actor-vronsky",
            character_name="Vronsky",
            based_on_character="Vronsky",
            source_corpus_id="corpus-b",
        ),
    ]

    instruction = _run(service.run_read_rehearsal(actors[0], scene))

    assert isinstance(instruction, ActorRehearsalInstruction)
    assert len(fake_corpus_service.calls) == 3
    assert [call["corpus_id"] for call in fake_corpus_service.calls] == [
        "corpus-a",
        "corpus-a",
        "corpus-a",
    ]
    assert all(call["top_k"] == 2 for call in fake_corpus_service.calls)
    assert instruction.supporting_sources == [
        SourceReference(
            actor_id="actor-anna",
            corpus_id="corpus-a",
            chunk_id="chunk_00001",
        )
    ]
    assert not (tmp_path / "runs").exists()


def test_rehearsal_retrieval_selects_unique_chunks_per_query_item(tmp_path):
    corpus_service = DuplicateCorpusService()
    service = RehearsalService(
        corpus_service=corpus_service,
        settings=_settings(tmp_path),
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query_plan = RehearsalQuery(
        query_id="query-1",
        actor_id="actor-anna",
        source_corpus_id="corpus-a",
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="relationships",
                why_this_category="first",
                query="query one",
            ),
            RehearsalQueryItem(
                selected_category="objective_or_need",
                why_this_category="second",
                query="query two",
            ),
            RehearsalQueryItem(
                selected_category="obstacle_or_pressure",
                why_this_category="third",
                query="query three",
            ),
            RehearsalQueryItem(
                selected_category="action_and_tactics",
                why_this_category="fourth",
                query="query four",
            ),
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )

    fragments = _run(service.retrieve_rehearsal_fragments(actor, query_plan, top_k=2))

    assert [fragment.chunk_id for fragment in fragments] == [
        "chunk-a",
        "chunk-b",
        "chunk-c",
    ]
    assert [call["query"] for call in corpus_service.calls] == [
        "query one",
        "query two",
        "query three",
        "query four",
    ]
    assert all(call["top_k"] == 2 for call in corpus_service.calls)


def test_retrieval_queries_overlap_and_merge_in_query_plan_order(tmp_path):
    class OrderedAsyncCorpusService:
        def __init__(self) -> None:
            self.release = asyncio.Event()
            self.entered = 0
            self.all_entered = asyncio.Event()

        async def retrieve(
            self,
            corpus_id,
            query,
            top_k=3,
            filters=None,
            *,
            limits=None,
        ):
            self.entered += 1
            if self.entered == 2:
                self.all_entered.set()
            await self.release.wait()
            chunk_id = "chunk-a" if query == "query one" else "chunk-b"
            return [RetrievedChunk(corpus_id=corpus_id, chunk_id=chunk_id, text=query)]

    async def scenario() -> list[RetrievedChunk]:
        corpus = OrderedAsyncCorpusService()
        service = RehearsalService(
            corpus_service=corpus,
            settings=_settings(tmp_path),
        )
        actor = ActorConfig(
            actor_id="actor-anna",
            character_name="Anna",
            based_on_character="Anna",
            source_corpus_id="corpus-a",
        )
        query = RehearsalQuery(
            query_id="query",
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            scene_id="scene-1",
            items=[
                RehearsalQueryItem(
                    selected_category="a",
                    why_this_category="a",
                    query="query one",
                ),
                RehearsalQueryItem(
                    selected_category="b",
                    why_this_category="b",
                    query="query two",
                ),
            ],
            created_at="2026-05-27T00:00:00+00:00",
        )
        task = asyncio.create_task(service.retrieve_rehearsal_fragments(actor, query))
        await corpus.all_entered.wait()
        corpus.release.set()
        return await task

    chunks = asyncio.run(scenario())
    assert [chunk.chunk_id for chunk in chunks] == ["chunk-a", "chunk-b"]


def test_rehearsal_retrieval_uses_settings_top_k_when_omitted(tmp_path):
    corpus_service = DuplicateCorpusService()
    service = RehearsalService(
        corpus_service=corpus_service,
        settings=_settings(tmp_path, retrieval_top_k=4),
        runs_dir=tmp_path / "runs",
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query_plan = RehearsalQuery(
        query_id="query-1",
        actor_id="actor-anna",
        source_corpus_id="corpus-a",
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="relationships",
                why_this_category="first",
                query="query one",
            ),
            RehearsalQueryItem(
                selected_category="objective_or_need",
                why_this_category="second",
                query="query two",
            ),
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )

    _run(service.retrieve_rehearsal_fragments(actor, query_plan))

    assert [call["top_k"] for call in corpus_service.calls] == [4, 4]


def test_retrieval_logs_safe_summary_without_query_or_fragment_text(
    tmp_path, caplog
) -> None:
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path, retrieval_top_k=2),
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query = RehearsalQuery(
        query_id="query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query="SECRET SEARCH QUERY",
            )
        ],
        created_at="2026-05-27T00:00:00+00:00",
    )

    with caplog.at_level(logging.INFO, logger="char_lab.services.rehearsal"):
        _run(service.retrieve_rehearsal_fragments(actor, query))

    assert "retrieval.end actor_id=actor-anna corpus_id=corpus-a" in caplog.text
    assert "selected_chunks=1" in caplog.text
    assert "SECRET SEARCH QUERY" not in caplog.text
    assert "Anna speaks with restraint" not in caplog.text


def test_retrieval_error_logs_type_and_message_without_query_content(
    tmp_path, caplog
) -> None:
    class FailingCorpusService:
        async def retrieve(
            self,
            corpus_id,
            query,
            top_k=3,
            filters=None,
            *,
            limits=None,
        ):
            raise RuntimeError("SECRET RETRIEVAL DETAIL")

    service = RehearsalService(
        corpus_service=FailingCorpusService(),
        settings=_settings(tmp_path),
    )
    actor = ActorConfig(
        actor_id="actor-anna",
        character_name="Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
    )
    query = RehearsalQuery(
        query_id="query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-1",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query="SECRET SEARCH QUERY",
            )
        ],
        created_at="2026-05-27T00:00:00+00:00",
    )

    with caplog.at_level(logging.WARNING, logger="char_lab.services.rehearsal"):
        with pytest.raises(RuntimeError):
            _run(service.retrieve_rehearsal_fragments(actor, query))

    assert (
        "retrieval.error actor_id=actor-anna corpus_id=corpus-a error=RuntimeError"
    ) in caplog.text
    assert "message='SECRET RETRIEVAL DETAIL'" in caplog.text
    assert "SECRET SEARCH QUERY" not in caplog.text


def test_rehearsal_instructions_preserve_actor_corpus_boundaries(tmp_path, monkeypatch):
    _install_rehearsal_chat(monkeypatch)
    fake_corpus_service = FakeCorpusService()
    original_corpora = dict(fake_corpus_service.corpora)
    service = RehearsalService(
        corpus_service=fake_corpus_service,
        settings=_settings(
            tmp_path,
            pre_read_model="query-model",
            post_read_model="post-model",
        ),
        query_prompt_path=_write_prompt(tmp_path / "pre_read.md"),
        post_read_prompt_path=_write_prompt(tmp_path / "post_read.md"),
        runs_dir=tmp_path / "runs",
    )
    scene = _scene()
    actors = [
        ActorConfig(
            actor_id="actor-anna",
            character_name="Anna",
            based_on_character="Anna",
            source_corpus_id="corpus-a",
        ),
        ActorConfig(
            actor_id="actor-vronsky",
            character_name="Vronsky",
            based_on_character="Vronsky",
            source_corpus_id="corpus-b",
        ),
    ]

    anna_instruction = _run(service.run_read_rehearsal(actors[0], scene))
    vronsky_instruction = _run(service.run_read_rehearsal(actors[1], scene))

    assert [call["corpus_id"] for call in fake_corpus_service.calls] == [
        "corpus-a",
        "corpus-a",
        "corpus-a",
        "corpus-b",
        "corpus-b",
        "corpus-b",
    ]
    assert anna_instruction.supporting_sources == [
        SourceReference(
            actor_id="actor-anna",
            corpus_id="corpus-a",
            chunk_id="chunk_00001",
        )
    ]
    assert (
        SourceReference(
            actor_id="actor-anna",
            corpus_id="corpus-b",
            chunk_id="chunk_00001",
        )
        not in anna_instruction.supporting_sources
    )

    assert vronsky_instruction.supporting_sources == [
        SourceReference(
            actor_id="actor-vronsky",
            corpus_id="corpus-b",
            chunk_id="chunk_00001",
        )
    ]
    assert (
        SourceReference(
            actor_id="actor-vronsky",
            corpus_id="corpus-a",
            chunk_id="chunk_00001",
        )
        not in vronsky_instruction.supporting_sources
    )

    assert fake_corpus_service.corpora == original_corpora
    assert fake_corpus_service.corpora["corpus-a"] not in anna_instruction.instruction
    assert (
        fake_corpus_service.corpora["corpus-b"] not in vronsky_instruction.instruction
    )


def test_post_read_instruction_requires_configured_model(tmp_path):
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=_settings(tmp_path),
        post_read_prompt_path=_write_prompt(tmp_path / "post_read.md"),
        runs_dir=tmp_path / "runs",
    )
    fragments = [
        RetrievedChunk(
            corpus_id="corpus-a",
            chunk_id="chunk_00001",
            text="Anna speaks with restraint.",
            metadata={"corpus_id": "corpus-a"},
        )
    ]

    with pytest.raises(RuntimeError, match="post-read model unavailable"):
        _run(
            service.generate_post_read_instruction(
                actor=ActorConfig(
                    actor_id="actor-anna",
                    character_name="Anna",
                    based_on_character="Anna",
                    source_corpus_id="corpus-a",
                ),
                scene=_scene(),
                fragments=fragments,
            )
        )


def test_post_read_llm_uses_system_prompt_file_and_human_runtime_input(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}
    expected_response = (
        "1. Lived past\n"
        "Use the old pressure.\n"
        "2. Objective\n"
        "You are trying to stay composed.\n"
        "3. Obstacle\n"
        "The room presses back.\n"
        "4. Actions\n"
        "Hold, deflect, test, soften.\n"
        "5. Do not play\n"
        "Do not quote."
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages
            captured["config"] = config

            class Response:
                content = expected_response

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChatOpenAI)
    prompt_path = tmp_path / "post_read.md"
    prompt_path.write_text(
        "SYSTEM PROMPT WITH UNRENDERED {character_name}",
        encoding="utf-8",
    )
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_post_read=LLMSettings(
            model="post-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
    )
    service = RehearsalService(
        corpus_service=FakeCorpusService(),
        settings=settings,
        post_read_prompt_path=prompt_path,
        runs_dir=tmp_path / "runs",
    )
    fragments = [
        RetrievedChunk(
            corpus_id="corpus-a",
            chunk_id="chunk_00001",
            text="Anna speaks with restraint.",
            metadata={"corpus_id": "corpus-a"},
        )
    ]

    instruction = _run(
        service.generate_post_read_instruction(
            actor=ActorConfig(
                actor_id="actor-anna",
                character_name="Performer Anna",
                based_on_character="Anna",
                source_corpus_id="corpus-a",
            ),
            scene=_scene(),
            fragments=fragments,
        )
    )

    messages = cast(list[Any], captured["messages"])
    assert messages[0].content == "SYSTEM PROMPT WITH UNRENDERED {character_name}"
    assert "character_name: Anna" in messages[1].content
    assert "character_name: Performer Anna" not in messages[1].content
    assert "new_scene_premise:" in messages[1].content
    assert "retrieved_fragments:" in messages[1].content
    assert "Anna speaks with restraint." in messages[1].content
    assert "source_ids:" not in messages[1].content
    assert "corpus_id:" not in messages[1].content
    assert "chunk_00001" not in messages[1].content
    assert captured["kwargs"]["model"] == "post-model"
    assert instruction.raw_response == expected_response
    assert cast(dict[str, Any], captured["config"])["metadata"] == {
        "phase": "rehearsal_post_read",
        "actor_id": "actor-anna",
        "corpus_id": "corpus-a",
        "provider": "openrouter",
        "model": "post-model",
    }


def test_post_read_uses_effective_llm_settings_without_reasoning_key(
    tmp_path, monkeypatch
):
    prompt_path = tmp_path / "prompts" / "post_override.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("OVERRIDE POST PROMPT", encoding="utf-8")
    captured: dict[str, Any] = {}

    class FakeChat:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        async def ainvoke(
            self, messages: object, config: object | None = None
        ) -> object:
            captured["messages"] = messages

            class Response:
                content = "Use a restrained attachment pressure."

            return Response()

    _install_rehearsal_chat_model(monkeypatch, FakeChat)
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        rehearsal_post_read=LLMSettings(
            model="post-default",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "post_default.md",
        ),
    )
    actor = ActorConfig(
        actor_id="actor-1",
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus-1",
    )
    scene = Scene(scene_id="scene-1", premise="A room must be cleared.")
    fragments = [
        RetrievedChunk(corpus_id="corpus-1", chunk_id="chunk-1", text="Fragment")
    ]
    service = RehearsalService(
        settings=settings,
        corpus_service=FakeCorpusService(),
    )

    _run(
        service.generate_post_read_instruction(
            actor,
            scene,
            fragments,
            llm_settings=LLMSettings(prompt_path=prompt_path, max_tokens=321),
        )
    )

    messages = cast(list[Any], captured["messages"])
    assert captured["kwargs"]["model"] == "post-default"
    assert captured["kwargs"]["temperature"] == 0.2
    assert captured["kwargs"]["max_completion_tokens"] == 321
    assert "reasoning" not in captured["kwargs"]
    assert messages[0].content == "OVERRIDE POST PROMPT"
