from __future__ import annotations

import json

from scripts.run_post_read import (
    build_post_read_info,
    build_post_read_input_from_inline_chunks,
    build_post_read_output,
    load_post_read_input_from_retrieval_log,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorRehearsalInstruction,
    LLMSettings,
    SourceReference,
)


def _assert_logged_llm(
    payload: dict,
    *,
    model: str | None,
    temperature: float | None,
    max_tokens: int | None,
    prompt_path,
    reasoning: dict | None = None,
) -> None:
    assert payload["llm"] == {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_path": str(prompt_path),
        "reasoning": reasoning,
    }


def _settings(tmp_path):
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        rehearsal_post_read=LLMSettings(
            model="post-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_post_read_json.md",
        ),
    )


def test_post_read_loads_chunks_and_metadata_from_retrieval_log(tmp_path):
    log_path = tmp_path / "retrieval.json"
    log_path.write_text(
        json.dumps(
            {
                "run_type": "retrieval",
                "retrieval_info": {
                    "query": {
                        "text": "Anna pressure",
                        "source": {
                            "query_id": "query-1",
                            "pre_read_input": {
                                "scene_character_name": "Anna",
                                "based_on_character_name": "Anna Karenina",
                                "scene": "A private room after a public slight.",
                                "actor_id": "actor-anna",
                                "source_corpus_id": "corpus-a",
                                "scene_id": "scene-1",
                            },
                        },
                    },
                    "corpus": {"corpus_id": "corpus-a"},
                },
                "retrieved_chunks": [
                    {
                        "corpus_id": "corpus-a",
                        "chunk_id": "chunk_00001",
                        "text": "Anna speaks with restraint.",
                        "score": 0.1,
                        "metadata": {"corpus_id": "corpus-a"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    post_read_input = load_post_read_input_from_retrieval_log(log_path)

    assert post_read_input.actor.actor_id == "actor-anna"
    assert post_read_input.actor.character_name == "Anna"
    assert post_read_input.actor.based_on_character == "Anna Karenina"
    assert post_read_input.actor.source_corpus_id == "corpus-a"
    assert post_read_input.scene.scene_id == "scene-1"
    assert post_read_input.scene.premise == "A private room after a public slight."
    assert post_read_input.query_id == "query-1"
    assert post_read_input.query_used == "Anna pressure"
    assert post_read_input.retrieved_chunks[0].chunk_id == "chunk_00001"
    assert post_read_input.retrieval_log_path == str(log_path)

    info = build_post_read_info(
        post_read_input=post_read_input,
        settings=_settings(tmp_path),
        llm_settings=_settings(tmp_path).rehearsal_post_read,
    )
    assert info["input"]["retrieval_log_path"] == str(log_path)
    assert "retrieval" not in info


def test_post_read_supports_inline_retrieved_chunks_json():
    post_read_input = build_post_read_input_from_inline_chunks(
        character_name="Anna",
        based_on_character="Anna Karenina",
        scene_text="A private room.",
        source_corpus_id="corpus-a",
        query_used="Anna pressure",
        retrieved_chunks_json=json.dumps(
            [
                {
                    "corpus_id": "corpus-a",
                    "chunk_id": "chunk_00001",
                    "text": "Anna speaks with restraint.",
                    "metadata": {"corpus_id": "corpus-a"},
                }
            ]
        ),
    )

    assert post_read_input.input_mode == "inline_chunks"
    assert post_read_input.actor.character_name == "Anna"
    assert post_read_input.actor.based_on_character == "Anna Karenina"
    assert post_read_input.query_used == "Anna pressure"
    assert post_read_input.retrieved_chunks[0].text == "Anna speaks with restraint."


def test_post_read_log_payload_keeps_primary_data_nested(tmp_path):
    settings = _settings(tmp_path)
    post_read_input = build_post_read_input_from_inline_chunks(
        character_name="Anna",
        based_on_character="Anna Karenina",
        scene_text="A private room.",
        source_corpus_id="corpus-a",
        query_used="Anna pressure",
        retrieved_chunks_json=json.dumps(
            [
                {
                    "corpus_id": "corpus-a",
                    "chunk_id": "chunk_00001",
                    "text": "Anna speaks with restraint.",
                    "metadata": {"corpus_id": "corpus-a"},
                }
            ]
        ),
    )
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="1. Lived past\nUse restraint.",
        supporting_sources=[
            SourceReference(
                actor_id="actor-experiment",
                corpus_id="corpus-a",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )
    post_read_info = build_post_read_info(
        post_read_input=post_read_input,
        settings=settings,
        llm_settings=settings.rehearsal_post_read,
    )
    payload = build_post_read_output(
        post_read_info=post_read_info,
        instruction=instruction,
    )

    assert payload["run_type"] == "rehearsal_post_read"
    assert "retrieved_chunk_ids" not in payload
    assert "generated_instruction" not in payload
    assert payload["post_read_info"]["input"]["based_on_character"] == "Anna Karenina"
    assert "source_corpus_id" not in payload["post_read_info"]["input"]
    assert "query_used" not in payload["post_read_info"]["input"]
    assert "retrieval_log_path" not in payload["post_read_info"]["input"]
    assert "retrieved_chunk_ids" not in payload["post_read_info"]["retrieval"]
    assert payload["post_read_info"]["retrieval"]["retrieved_chunk_previews"][0][
        "chunk_id"
    ] == "chunk_00001"
    _assert_logged_llm(
        payload["post_read_info"],
        model="post-model",
        temperature=0.2,
        max_tokens=800,
        prompt_path=tmp_path / "prompts" / "rehearsal_post_read_json.md",
    )
    assert payload["post_read_info"]["provider"]["openrouter_base_url"] == (
        settings.openrouter_base_url
    )
    assert payload["instruction"]["supporting_sources"] == [
        {
            "actor_id": "actor-experiment",
            "corpus_id": "corpus-a",
            "chunk_id": "chunk_00001",
        }
    ]
