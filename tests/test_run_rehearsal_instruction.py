from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, cast

from scripts import run_rehearsal_instruction
from scripts.run_rehearsal_instruction import (
    build_rehearsal_instruction_experiment,
    build_rehearsal_instruction_log_payload,
    build_rehearsal_instruction_output,
    default_rehearsal_instruction_runs_dir,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import CorpusInfo, RehearsalQuery, RetrievedChunk


def _settings(tmp_path: Path, retrieval_top_k: int = 3) -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        rag_runs_dir=tmp_path / "runs" / "rag_lab",
        openrouter_api_key="test-key",
        rehearsal_pre_read_query_model="query-model",
        rehearsal_post_read_model="post-model",
        rehearsal_retrieval_top_k=retrieval_top_k,
    )


def _write_prompts(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "rehearsal_pre_read_query.md").write_text(
        "PRE READ SYSTEM",
        encoding="utf-8",
    )
    (prompts_dir / "rehearsal_post_read_json.md").write_text(
        "POST READ SYSTEM",
        encoding="utf-8",
    )


def _install_chat(monkeypatch, captured: dict[str, list[Any]]) -> None:
    class FakeResponse:
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.model = str(kwargs["model"])

        def invoke(self, messages: object) -> FakeResponse:
            captured.setdefault(self.model, []).append(messages)
            if self.model == "query-model":
                return FakeResponse(
                    json.dumps(
                        {
                            "queries": [
                                {
                                    "selected_category": "relationships",
                                    "why_this_category": "first",
                                    "query": "Anna relationships pressure",
                                },
                                {
                                    "selected_category": "objective_or_need",
                                    "why_this_category": "second",
                                    "query": "Anna wants composure",
                                },
                                {
                                    "selected_category": "obstacle_or_pressure",
                                    "why_this_category": "third",
                                    "query": "Anna public shame pressure",
                                },
                            ]
                        }
                    )
                )
            return FakeResponse(
                "1. Lived past\n"
                "Use the old restraint.\n"
                "2. Objective\n"
                "Stay composed while testing the room.\n"
                "3. Obstacle\n"
                "Public shame keeps narrowing the choices.\n"
                "4. Actions\n"
                "Hold, deflect, test, soften.\n"
                "5. Do not play\n"
                "Do not quote the source."
            )

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)


def _install_corpus_service(monkeypatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    class FakeRegistry:
        def load_info(self, corpus_id: str) -> CorpusInfo:
            return CorpusInfo(
                corpus_id=corpus_id,
                title="Corpus A",
                author="Author",
                language="en",
                source_path=f"corpora/{corpus_id}/source.txt",
                vector_store_path=f"corpora/{corpus_id}/vector_store",
                embedding_model="deterministic-hash-v1",
                splitter_config={"chunk_size": 1000},
                chunk_count=1,
                created_at=datetime.now(timezone.utc).isoformat(),
            )

    class FakeCorpusService:
        def __init__(self, settings: Settings) -> None:
            self.settings = settings
            self.registry = FakeRegistry()

        def retrieve(
            self,
            corpus_id: str,
            query: str,
            top_k: int = 3,
            filters: dict[str, Any] | None = None,
        ) -> list[RetrievedChunk]:
            calls.append(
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
                    text="Anna speaks with restraint when exposed to pressure.",
                    score=0.1,
                    metadata={"corpus_id": corpus_id, "chunk_id": "chunk_00001"},
                )
            ]

    monkeypatch.setattr(run_rehearsal_instruction, "CorpusService", FakeCorpusService)
    return calls


def test_rehearsal_instruction_experiment_runs_pre_read_retrieval_and_post_read(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    retrieval_calls = _install_corpus_service(monkeypatch)

    experiment = build_rehearsal_instruction_experiment(
        character_name="Actor Anna",
        based_on_character="Anna",
        new_scene_premise="Anna must answer after a public slight.",
        source_corpus_id="corpus-a",
        actor_id="actor-anna",
        scene_id="scene-1",
        top_k=2,
        settings=_settings(tmp_path),
    )
    query_plan = cast(RehearsalQuery, experiment.pre_read_payload["query_plan"])
    instruction = cast(dict[str, Any], experiment.post_read_payload["instruction"])

    assert len(query_plan.items) == 3
    assert retrieval_calls == [
        {
            "corpus_id": "corpus-a",
            "query": item.query,
            "top_k": 2,
            "filters": None,
        }
        for item in query_plan.items
    ]
    assert query_plan.actor_id == "actor-anna"
    assert query_plan.source_corpus_id == "corpus-a"
    assert (
        experiment.pre_read_payload["pre_read_info"]["input"]["scene_character_name"]
        == "Actor Anna"
    )
    assert (
        experiment.pre_read_payload["pre_read_info"]["input"][
            "based_on_character_name"
        ]
        == "Anna"
    )
    assert instruction["supporting_sources"] == [
        {
            "actor_id": "actor-anna",
            "corpus_id": "corpus-a",
            "chunk_id": "chunk_00001",
        }
    ]

    pre_read_messages = cast(list[Any], captured["query-model"][0])
    assert "based_on_character_name: Anna" in pre_read_messages[1].content
    assert "scene_character_name: Actor Anna" in pre_read_messages[1].content
    assert "character_name:" not in str(pre_read_messages[1].content).splitlines()

    post_messages = cast(list[Any], captured["post-model"][0])
    assert post_messages[0].content == "POST READ SYSTEM"
    assert "character_name: Actor Anna" in post_messages[1].content
    assert "new_scene_premise:" in post_messages[1].content
    assert "Anna must answer after a public slight." in post_messages[1].content
    assert "retrieved_fragments:" in post_messages[1].content
    assert "Anna speaks with restraint when exposed to pressure." in post_messages[1].content
    assert "source_ids:" not in post_messages[1].content
    assert "corpus_id:" not in post_messages[1].content
    assert "chunk_00001" not in post_messages[1].content
    assert "score:" not in post_messages[1].content


def test_rehearsal_instruction_outputs_instruction_and_nested_stage_payload(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    retrieval_calls = _install_corpus_service(monkeypatch)

    experiment = build_rehearsal_instruction_experiment(
        character_name="Anna",
        based_on_character="Anna",
        new_scene_premise="Anna must answer after a public slight.",
        source_corpus_id="corpus-a",
        settings=_settings(tmp_path, retrieval_top_k=5),
    )
    output = build_rehearsal_instruction_output(experiment)
    detailed_output = build_rehearsal_instruction_output(experiment, show_info=True)
    log_payload = build_rehearsal_instruction_log_payload(experiment)
    query_plan = cast(RehearsalQuery, experiment.pre_read_payload["query_plan"])

    assert default_rehearsal_instruction_runs_dir(_settings(tmp_path)) == (
        tmp_path / "runs" / "rehearsal_instruction"
    )
    assert output["run_type"] == "rehearsal_instruction"
    assert output["instruction"]["supporting_sources"] == [
        {
            "actor_id": "actor-experiment",
            "corpus_id": "corpus-a",
            "chunk_id": "chunk_00001",
        }
    ]
    assert "pre_read" not in output
    json.dumps(detailed_output)
    assert detailed_output["pre_read"]["query_plan"]["query_id"] == (
        query_plan.query_id
    )
    assert log_payload["run_type"] == "rehearsal_instruction"
    assert log_payload["pre_read"]["run_type"] == "rehearsal_pre_read_query"
    assert log_payload["retrieval"]["run_type"] == "retrieval"
    assert log_payload["post_read"]["run_type"] == "rehearsal_post_read"
    assert "instruction" not in log_payload
    assert (
        log_payload["retrieval"]["retrieval_info"]["query"]["mode"]
        == "rehearsal_pre_read_items"
    )
    assert (
        log_payload["retrieval"]["retrieval_info"]["query"]["source"][
            "query_item_count"
        ]
        == len(query_plan.items)
    )
    assert "retrieval" not in log_payload["post_read"]["post_read_info"]
    assert [call["top_k"] for call in retrieval_calls] == [5, 5, 5]
    assert log_payload["retrieval"]["retrieval_info"]["query"]["top_k"] == 5
