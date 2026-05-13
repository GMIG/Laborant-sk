from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from scripts.run_actor_turn import (
    ActorTurnArgs,
    ActorTurnExperiment,
    build_actor_turn_info,
    build_actor_turn_experiment,
    build_actor_turn_input_from_cli,
    build_actor_turn_log_payload,
    build_actor_turn_output,
    default_actor_turn_runs_dir,
    load_actor_turn_input_from_instruction_log,
    load_actor_turn_input_from_rehearsal_instruction_log,
    parse_args,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    SourceReference,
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
    )


def _write_prompt(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "take_actor_prompt.md").write_text(
        "ACTOR SYSTEM PROMPT",
        encoding="utf-8",
    )


def _install_chat(monkeypatch, captured: dict[str, list[Any]]) -> None:
    class FakeResponse:
        content = "ACTION: folds the letter\nLINE: I will answer later."
        tool_calls = [
            {
                "name": "propose_conversation_item",
                "args": {"proposed_conversation_item": "the sealed letter"},
            }
        ]

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.model = str(kwargs["model"])

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> FakeResponse:
            captured.setdefault(self.model, []).append(messages)
            return FakeResponse()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)


def test_parse_args_returns_typed_actor_turn_args_for_conversation_item():
    args = parse_args(
        [
            "--actor-instructions",
            "Stay contained.",
            "--character-name",
            "Actor Anna",
            "--based-on-character",
            "Anna",
            "--source-corpus-id",
            "corpus-a",
            "--proposed-conversation-item",
            "the old photograph",
        ]
    )

    assert isinstance(args, ActorTurnArgs)
    assert args.actor_instructions == "Stay contained."
    assert args.instruction_log is None
    assert args.proposed_conversation_item == "the old photograph"


def test_actor_turn_experiment_supports_inline_inputs(tmp_path, monkeypatch):
    _write_prompt(tmp_path)
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    actor_turn_input = build_actor_turn_input_from_cli(
        character_name="Actor Anna",
        based_on_character="Anna",
        source_corpus_id="corpus-a",
        actor_instructions="Use restraint as pressure.",
        actor_id="actor-anna",
        proposed_conversation_item="the old photograph",
        supporting_sources_json=json.dumps(
            [
                {
                    "actor_id": "actor-anna",
                    "corpus_id": "corpus-a",
                    "chunk_id": "chunk_00001",
                }
            ]
        ),
    )

    experiment = build_actor_turn_experiment(
        actor_turn_input=actor_turn_input,
        settings=_settings(tmp_path),
    )
    output = build_actor_turn_output(experiment)
    detailed_output = build_actor_turn_output(experiment, show_info=True)
    messages = cast(list[Any], captured["actor-model"][0])

    assert default_actor_turn_runs_dir(_settings(tmp_path)) == (
        tmp_path / "runs" / "actor_turn"
    )
    assert output == {
        "run_type": "actor_turn",
        "actor_turn": {
            "raw_reply": "ACTION: folds the letter\nLINE: I will answer later.",
            "action": "folds the letter",
            "line": "I will answer later.",
            "proposed_conversation_item": "the sealed letter",
        },
    }
    assert detailed_output["actor_turn_info"]["input"]["mode"] == "inline"
    assert detailed_output["actor_turn_info"]["input"]["scene_state"] == ""
    assert detailed_output["actor_turn_info"]["input"]["recent_dialogue"] == ""
    assert detailed_output["actor_turn_info"]["input"][
        "proposed_conversation_item"
    ] == "the old photograph"
    assert messages[0].content == "ACTOR SYSTEM PROMPT"
    assert "character_name: Actor Anna" in messages[1].content
    assert "Use restraint as pressure." in messages[1].content
    assert "proposed_conversation_item:" in messages[1].content
    assert "the old photograph" in messages[1].content


def test_actor_turn_loads_rehearsal_instruction_log(tmp_path):
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="Stay composed while testing the room.",
        supporting_sources=[
            SourceReference(
                actor_id="actor-anna",
                corpus_id="corpus-a",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )
    log_path = tmp_path / "rehearsal_instruction.json"
    log_path.write_text(
        json.dumps(
            {
                "run_type": "rehearsal_instruction",
                "pre_read": {
                    "pre_read_info": {
                        "input": {
                            "scene_character_name": "Actor Anna",
                            "based_on_character_name": "Anna",
                            "actor_id": "actor-anna",
                            "source_corpus_id": "corpus-a",
                        }
                    }
                },
                "retrieval": {
                    "retrieval_info": {
                        "corpus": {
                            "corpus_id": "corpus-a",
                        }
                    }
                },
                "post_read": {
                    "post_read_info": {
                        "input": {
                            "character_name": "Actor Anna",
                            "actor_id": "actor-anna",
                        }
                    },
                    "instruction": instruction.model_dump(mode="json"),
                },
            }
        ),
        encoding="utf-8",
    )

    actor_turn_input = load_actor_turn_input_from_rehearsal_instruction_log(log_path)

    assert actor_turn_input.input_mode == "rehearsal_instruction_log"
    assert actor_turn_input.instruction_log_path == str(log_path)
    assert actor_turn_input.actor.actor_id == "actor-anna"
    assert actor_turn_input.actor.character_name == "Actor Anna"
    assert actor_turn_input.actor.based_on_character == "Anna"
    assert actor_turn_input.actor.source_corpus_id == "corpus-a"
    assert actor_turn_input.instruction == instruction


def test_actor_turn_loads_post_read_run_result(tmp_path):
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="Stay composed while testing the room.",
        supporting_sources=[
            SourceReference(
                actor_id="actor-anna",
                corpus_id="corpus-a",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-08T00:00:00+00:00",
    )
    log_path = tmp_path / "post_read.json"
    log_path.write_text(
        json.dumps(
            {
                "run_type": "rehearsal_post_read",
                "post_read_info": {
                    "input": {
                        "character_name": "Actor Anna",
                        "based_on_character": "Anna",
                        "actor_id": "actor-anna",
                    }
                },
                "instruction": instruction.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )

    actor_turn_input = load_actor_turn_input_from_instruction_log(log_path)

    assert actor_turn_input.input_mode == "post_read_log"
    assert actor_turn_input.instruction_log_path == str(log_path)
    assert actor_turn_input.actor.actor_id == "actor-anna"
    assert actor_turn_input.actor.character_name == "Actor Anna"
    assert actor_turn_input.actor.based_on_character == "Anna"
    assert actor_turn_input.actor.source_corpus_id == "corpus-a"
    assert actor_turn_input.instruction == instruction


def test_actor_turn_log_payload_keeps_turn_nested():
    payload = build_actor_turn_log_payload(
        ActorTurnExperiment(
            actor_turn_info={"input": {"mode": "inline"}},
            actor_turn=ActorTurn(
                raw_reply="ACTION: [none]\nLINE: [silence]",
                action="[none]",
                line="[silence]",
                proposed_conversation_item="the old photograph",
            ),
        )
    )

    assert payload["run_type"] == "actor_turn"
    assert "raw_reply" not in payload
    assert payload["actor_turn_info"]["input"]["mode"] == "inline"
    assert payload["actor_turn"].proposed_conversation_item == "the old photograph"


def test_actor_turn_cli_model_and_temperature_become_llm_override(tmp_path):
    prompt_path = tmp_path / "prompts" / "take_actor_prompt.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("ACTOR PROMPT", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        actor_turn=LLMSettings(
            model="default-actor-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
    )
    actor_turn_input = build_actor_turn_input_from_cli(
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus",
        actor_instructions="Stay contained.",
        actor_id="actor",
        model_name="override-model",
        temperature=0.9,
        proposed_conversation_item="the ledger",
    )

    assert actor_turn_input.actor.llm_settings == LLMSettings(
        model="override-model",
        temperature=0.9,
    )
    info = build_actor_turn_info(
        actor_turn_input=actor_turn_input,
        settings=settings,
        llm_settings=LLMSettings(
            model="override-model",
            temperature=0.9,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
    )

    assert info["llm"]["model"] == "override-model"
    assert info["llm"]["temperature"] == 0.9
    assert info["input"]["proposed_conversation_item"] == "the ledger"
