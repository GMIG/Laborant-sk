from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts import run_rehearsal_instruction
from scripts.run_preset_rehearsal_and_take import (
    PresetRehearsalAndTakeExperiment,
    build_preset_rehearsal_and_take_experiment,
    build_preset_rehearsal_and_take_log_payload,
    build_preset_rehearsal_and_take_output,
    default_preset_rehearsal_and_take_runs_dir,
    load_preset,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorTurn,
    CorpusInfo,
    LLMSettings,
    RetrievedChunk,
    TakeResult,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        actor_turn=LLMSettings(
            model="actor-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "take_actor_prompt.md",
        ),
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
    (prompts_dir / "take_actor_prompt.md").write_text(
        "ACTOR SYSTEM PROMPT",
        encoding="utf-8",
    )


def _preset_payload() -> dict[str, Any]:
    return {
        "preset_id": "room-clearout-two-actors",
        "max_turns": 3,
        "top_k": 2,
        "scene": {
            "scene_id": "room",
            "description": (
                "Two people must clear out someone else's room after the "
                "owner's death."
            ),
        },
        "actors": [
            {
                "actor_id": "olenka",
                "scene_character_name": "Fekla",
                "based_on_character_name": "Olenka",
                "source_corpus_id": "chekhov",
            },
            {
                "actor_id": "holmes",
                "scene_character_name": "Papa Molo",
                "based_on_character_name": "Sherlock Holmes",
                "source_corpus_id": "doyle",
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
    actor_replies = [
        (
            "ACTION: touches the trunk\nLINE: We cannot throw that away.",
            "the locked trunk",
        ),
        (
            "ACTION: checks his watch\nLINE: We have until evening.",
            "the pocket watch",
        ),
        ("ACTION: [none]\nLINE: Then give me one minute.", ""),
    ]

    class FakeResponse:
        def __init__(
            self,
            content: str,
            proposed_conversation_item: str = "",
        ) -> None:
            self.content = content
            self.tool_calls = (
                [
                    {
                        "name": "propose_conversation_item",
                        "args": {
                            "proposed_conversation_item": (
                                proposed_conversation_item
                            )
                        },
                    }
                ]
                if proposed_conversation_item
                else []
            )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.model = str(kwargs["model"])

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> FakeResponse:
            captured.setdefault(self.model, []).append(messages)
            if self.model == "query-model":
                based_on_character = (
                    "Olenka"
                    if "based_on_character_name: Olenka" in str(messages)
                    else "Sherlock Holmes"
                )
                return FakeResponse(
                    json.dumps(
                        {
                            "queries": [
                                {
                                    "selected_category": "relationships",
                                    "why_this_category": "first",
                                    "query": (
                                        f"{based_on_character} relationship pressure"
                                    ),
                                },
                                {
                                    "selected_category": "objective_or_need",
                                    "why_this_category": "second",
                                    "query": (
                                        f"{based_on_character} objective pressure"
                                    ),
                                },
                                {
                                    "selected_category": "obstacle_or_pressure",
                                    "why_this_category": "third",
                                    "query": (
                                        f"{based_on_character} obstacle pressure"
                                    ),
                                },
                            ]
                        }
                    )
                )
            if self.model == "post-model":
                return FakeResponse(
                    "1. Lived past\n"
                    "Use restraint.\n"
                    "2. Objective\n"
                    "Press the room partner.\n"
                    "3. Obstacle\n"
                    "Time narrows the choice.\n"
                    "4. Actions\n"
                    "Hold, test, deflect.\n"
                    "5. Do not play\n"
                    "Do not quote the source."
                )
            content, proposed_conversation_item = actor_replies[
                len(captured[self.model]) - 1
            ]
            return FakeResponse(content, proposed_conversation_item)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)


def _install_corpus_service(monkeypatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    class FakeRegistry:
        def load_info(self, corpus_id: str) -> CorpusInfo:
            return CorpusInfo(
                corpus_id=corpus_id,
                title=f"Corpus {corpus_id}",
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
                    text=f"{corpus_id} source pressure.",
                    score=0.1,
                    metadata={"corpus_id": corpus_id, "chunk_id": "chunk_00001"},
                )
            ]

    monkeypatch.setattr(run_rehearsal_instruction, "CorpusService", FakeCorpusService)
    return calls


def test_load_preset_maps_scene_and_actor_fields(tmp_path):
    preset = load_preset(_write_preset(tmp_path))

    assert preset.preset_id == "room-clearout-two-actors"
    assert preset.max_turns == 3
    assert preset.top_k == 2
    assert preset.scene.scene_id == "room"
    assert preset.scene.description.startswith("Two people must clear out")
    assert preset.actors[0].actor_id == "olenka"
    assert preset.actors[0].scene_character_name == "Fekla"
    assert preset.actors[0].based_on_character_name == "Olenka"
    assert preset.actors[0].source_corpus_id == "chekhov"


def test_preset_experiment_runs_rehearsal_for_each_actor_then_take(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    retrieval_calls = _install_corpus_service(monkeypatch)

    experiment = build_preset_rehearsal_and_take_experiment(
        preset=load_preset(_write_preset(tmp_path)),
        settings=_settings(tmp_path),
    )
    output = build_preset_rehearsal_and_take_output(experiment)
    full_payload = build_preset_rehearsal_and_take_output(
        experiment,
        show_info=True,
    )

    assert default_preset_rehearsal_and_take_runs_dir(_settings(tmp_path)) == (
        tmp_path / "runs" / "preset_rehearsal_and_take"
    )
    assert len(captured["query-model"]) == 2
    assert len(captured["post-model"]) == 2
    assert len(captured["actor-model"]) == 3
    assert len(retrieval_calls) == 6
    assert {call["top_k"] for call in retrieval_calls} == {2}
    assert output["run_type"] == "preset_rehearsal_and_take"
    assert output["preset_id"] == "room-clearout-two-actors"
    assert "actor_results" not in output
    assert output["take_result"]["scene_id"] == "room"
    assert [entry["character_name"] for entry in output["take_result"]["recent_dialogue"]] == [
        "Fekla",
        "Papa Molo",
        "Fekla",
    ]
    assert (
        output["take_result"]["recent_dialogue"][2]["turn"]["line"]
        == "Then give me one minute."
    )
    assert [
        entry["proposed_conversation_item"]
        for entry in output["take_result"]["recent_dialogue"]
    ] == [
        "the locked trunk",
        "the pocket watch",
        "",
    ]
    assert [
        turn["proposed_conversation_item"]
        for turn in output["take_result"]["turns"]
    ] == [
        "the locked trunk",
        "the pocket watch",
        "",
    ]
    assert full_payload["actor_results"][0]["actor"]["actor_id"] == "olenka"
    assert full_payload["actor_results"][0]["pre_read"]["run_type"] == (
        "rehearsal_pre_read_query"
    )
    assert full_payload["actor_results"][0]["retrieval"]["run_type"] == "retrieval"
    assert full_payload["actor_results"][0]["post_read"]["run_type"] == (
        "rehearsal_post_read"
    )


def test_preset_log_payload_keeps_full_nested_result():
    experiment = PresetRehearsalAndTakeExperiment(
        preset_info={"preset_id": "preset-1"},
        actor_results=[],
        take_result=TakeResult(
            scene_id="scene-1",
            max_turns=1,
            turns=[
                ActorTurn(
                    raw_reply="ACTION: [none]\nLINE: [silence]",
                    action="[none]",
                    line="[silence]",
                )
            ],
            recent_dialogue=[],
        ),
    )

    payload = build_preset_rehearsal_and_take_log_payload(experiment)

    assert payload["run_type"] == "preset_rehearsal_and_take"
    assert payload["preset_info"]["preset_id"] == "preset-1"
    assert "actor_results" in payload
    assert "take_result" in payload


def test_preset_log_payload_records_take_llm_defaults_and_actor_overrides(
    tmp_path, monkeypatch
):
    _write_prompts(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    _install_corpus_service(monkeypatch)
    payload = _preset_payload()
    payload["actors"][0]["llm_settings"] = {
        "temperature": 0.4,
        "max_tokens": 500,
        "reasoning": {"effort": "low"},
    }

    experiment = build_preset_rehearsal_and_take_experiment(
        preset=load_preset(_write_preset(tmp_path, payload)),
        settings=_settings(tmp_path),
    )
    log_payload = build_preset_rehearsal_and_take_log_payload(experiment)

    assert log_payload["actor_results"][0]["pre_read"]["pre_read_info"]["llm"] == {
        "model": "query-model",
        "temperature": 0,
        "max_tokens": 800,
        "prompt_path": str(tmp_path / "prompts" / "rehearsal_pre_read_query.md"),
        "reasoning": None,
    }
    assert log_payload["actor_results"][0]["post_read"]["post_read_info"]["llm"] == {
        "model": "post-model",
        "temperature": 0.2,
        "max_tokens": 800,
        "prompt_path": str(tmp_path / "prompts" / "rehearsal_post_read_json.md"),
        "reasoning": None,
    }
    assert log_payload["take_info"]["llm"]["actor_turn_default"] == {
        "model": "actor-model",
        "temperature": 0.2,
        "max_tokens": 800,
        "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
        "reasoning": None,
    }
    assert log_payload["take_info"]["llm"]["actor_effective"] == {
        "olenka": {
            "model": "actor-model",
            "temperature": 0.4,
            "max_tokens": 500,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": {"effort": "low"},
        },
        "holmes": {
            "model": "actor-model",
            "temperature": 0.2,
            "max_tokens": 800,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": None,
        },
    }
    assert log_payload["take_info"]["llm"]["actor_overrides"] == {
        "olenka": {
            "model": "actor-model",
            "temperature": 0.4,
            "max_tokens": 500,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": {"effort": "low"},
        }
    }
    assert log_payload["take_info"]["provider"]["openrouter_base_url"] == (
        _settings(tmp_path).openrouter_base_url
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update({"actors": []}),
        lambda payload: payload["scene"].pop("description"),
        lambda payload: payload["actors"][0].pop("source_corpus_id"),
        lambda payload: payload.update({"max_turns": 0}),
        lambda payload: payload.update({"top_k": 0}),
    ],
)
def test_preset_validation_rejects_invalid_payloads(tmp_path, mutate):
    payload = _preset_payload()
    mutate(payload)

    with pytest.raises(ValidationError):
        load_preset(_write_preset(tmp_path, payload))
