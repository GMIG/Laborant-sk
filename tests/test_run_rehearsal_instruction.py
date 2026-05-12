from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from scripts import run_rehearsal_instruction
from scripts.run_rehearsal_instruction import (
    build_preset_rehearsal_post_read_experiment,
    build_preset_rehearsal_post_read_output,
    build_rehearsal_instruction_experiment,
    build_rehearsal_instruction_log_payload,
    build_rehearsal_instruction_output,
    default_rehearsal_instruction_runs_dir,
    default_rehearsal_post_read_runs_dir,
    load_rehearsal_preset,
    save_preset_rehearsal_post_read_logs,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    CorpusInfo,
    LLMSettings,
    RehearsalQuery,
    RetrievedChunk,
)


def _settings(tmp_path: Path, retrieval_top_k: int = 3) -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_pre_read=LLMSettings(
            model="query-model",
            temperature=0,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
        ),
        rehearsal_post_read=LLMSettings(
            model="post-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_post_read_json.md",
        ),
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


def _preset_payload() -> dict[str, Any]:
    return {
        "preset_id": "room-clearout-two-actors",
        "max_turns": 4,
        "top_k": 2,
        "scene": {
            "scene_id": "room",
            "description": "Two actors clear a room after a death.",
        },
        "actors": [
            {
                "actor_id": "anna",
                "scene_character_name": "Actor Anna",
                "based_on_character_name": "Anna",
                "source_corpus_id": "corpus-a",
            },
            {
                "actor_id": "vronsky",
                "scene_character_name": "Actor Vronsky",
                "based_on_character_name": "Vronsky",
                "source_corpus_id": "corpus-b",
            },
        ],
    }


def _write_preset(tmp_path: Path, payload: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "preset.json"
    path.write_text(
        json.dumps(payload or _preset_payload()),
        encoding="utf-8",
    )
    return path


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
                based_on_character = (
                    "Vronsky"
                    if "based_on_character_name: Vronsky" in str(messages)
                    else "Anna"
                )
                return FakeResponse(
                    json.dumps(
                        {
                            "queries": [
                                {
                                    "selected_category": "relationships",
                                    "why_this_category": "first",
                                    "query": (
                                        f"{based_on_character} relationships pressure"
                                    ),
                                },
                                {
                                    "selected_category": "objective_or_need",
                                    "why_this_category": "second",
                                    "query": (
                                        f"{based_on_character} wants composure"
                                    ),
                                },
                                {
                                    "selected_category": "obstacle_or_pressure",
                                    "why_this_category": "third",
                                    "query": (
                                        f"{based_on_character} public shame pressure"
                                    ),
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


def test_rehearsal_preset_loads_scene_and_actor_fields(tmp_path):
    preset = load_rehearsal_preset(_write_preset(tmp_path))

    assert preset.preset_id == "room-clearout-two-actors"
    assert preset.top_k == 2
    assert preset.scene.scene_id == "room"
    assert preset.scene.description == "Two actors clear a room after a death."
    assert preset.actors[0].actor_id == "anna"
    assert preset.actors[0].scene_character_name == "Actor Anna"
    assert preset.actors[0].based_on_character_name == "Anna"
    assert preset.actors[0].source_corpus_id == "corpus-a"


def test_rehearsal_preset_runs_all_actors_and_outputs_post_read_payloads(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    retrieval_calls = _install_corpus_service(monkeypatch)

    experiment = build_preset_rehearsal_post_read_experiment(
        preset=load_rehearsal_preset(_write_preset(tmp_path)),
        settings=_settings(tmp_path),
    )
    output = build_preset_rehearsal_post_read_output(experiment)
    detailed_output = build_preset_rehearsal_post_read_output(
        experiment,
        show_info=True,
    )

    assert default_rehearsal_post_read_runs_dir(_settings(tmp_path)) == (
        tmp_path / "runs" / "rehearsal_post_read"
    )
    assert len(captured["query-model"]) == 2
    assert len(captured["post-model"]) == 2
    assert len(retrieval_calls) == 6
    assert {call["top_k"] for call in retrieval_calls} == {2}
    assert output["run_type"] == "preset_rehearsal_post_read"
    assert output["preset_id"] == "room-clearout-two-actors"
    assert [result["actor_id"] for result in output["results"]] == [
        "anna",
        "vronsky",
    ]
    assert output["results"][0]["post_read"]["run_type"] == "rehearsal_post_read"
    assert "pre_read" not in output["results"][0]
    assert "retrieval" not in output["results"][0]
    assert detailed_output["results"][0]["pre_read"]["run_type"] == (
        "rehearsal_pre_read_query"
    )
    assert detailed_output["results"][0]["retrieval"]["run_type"] == "retrieval"
    assert detailed_output["results"][0]["post_read"]["run_type"] == (
        "rehearsal_post_read"
    )


def test_rehearsal_preset_actor_llm_settings_do_not_override_pre_and_post_read_logs(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    _install_corpus_service(monkeypatch)
    payload = _preset_payload()
    payload["actors"][0]["llm_settings"] = {
        "temperature": 0.6,
        "max_tokens": 444,
        "reasoning": {"effort": "low"},
    }

    experiment = build_preset_rehearsal_post_read_experiment(
        preset=load_rehearsal_preset(_write_preset(tmp_path, payload)),
        settings=_settings(tmp_path),
    )

    first_result = experiment.results[0]
    assert first_result["pre_read"]["pre_read_info"]["llm"] == {
        "model": "query-model",
        "temperature": 0,
        "max_tokens": 800,
        "prompt_path": str(tmp_path / "prompts" / "rehearsal_pre_read_query.md"),
        "reasoning": None,
    }
    assert first_result["post_read"]["post_read_info"]["llm"] == {
        "model": "post-model",
        "temperature": 0.2,
        "max_tokens": 800,
        "prompt_path": str(tmp_path / "prompts" / "rehearsal_post_read_json.md"),
        "reasoning": None,
    }
    second_result = experiment.results[1]
    assert second_result["pre_read"]["pre_read_info"]["llm"]["temperature"] == 0
    assert second_result["post_read"]["post_read_info"]["llm"]["temperature"] == 0.2


def test_preset_rehearsal_post_read_save_logs_use_actor_ids(tmp_path, monkeypatch):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    _install_corpus_service(monkeypatch)

    experiment = build_preset_rehearsal_post_read_experiment(
        preset=load_rehearsal_preset(_write_preset(tmp_path)),
        settings=_settings(tmp_path),
    )
    output = build_preset_rehearsal_post_read_output(experiment)
    paths = save_preset_rehearsal_post_read_logs(
        experiment,
        runs_dir=tmp_path / "runs",
    )

    assert len(paths) == 2
    assert "anna" in paths[0].name
    assert "vronsky" in paths[1].name
    assert output["results"][0].get("log_path") is None

    saved = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert saved[0]["run_type"] == "rehearsal_post_read"
    assert saved[0]["post_read_info"]["input"]["actor_id"] == "anna"
    assert saved[1]["run_type"] == "rehearsal_post_read"
    assert saved[1]["post_read_info"]["input"]["actor_id"] == "vronsky"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update({"actors": []}),
        lambda payload: payload["scene"].pop("description"),
        lambda payload: payload["actors"][0].pop("source_corpus_id"),
        lambda payload: payload.update({"top_k": 0}),
    ],
)
def test_rehearsal_preset_validation_rejects_invalid_payloads(tmp_path, mutate):
    payload = _preset_payload()
    mutate(payload)

    with pytest.raises(ValidationError):
        load_rehearsal_preset(_write_preset(tmp_path, payload))
