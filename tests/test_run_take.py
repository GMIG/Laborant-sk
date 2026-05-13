from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from scripts.run_take import (
    TakeExperiment,
    build_take_experiment,
    build_take_log_payload,
    build_take_output,
    default_take_runs_dir,
    load_take_input_from_post_read_logs,
    parse_actor_llm_settings_json,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    RecentDialogueEntry,
    SourceReference,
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
    )


def _write_prompt(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "take_actor_prompt.md").write_text(
        "ACTOR SYSTEM PROMPT",
        encoding="utf-8",
    )


def _post_read_log(
    path: Path,
    *,
    actor_id: str,
    character_name: str,
    based_on_character: str | None,
    corpus_id: str,
    scene_id: str = "scene-room",
    scene: str = "Two people clear a room after a death.",
) -> ActorRehearsalInstruction:
    instruction = ActorRehearsalInstruction(
        instruction_id=f"{actor_id}-instruction",
        instruction=f"Instruction for {character_name}.",
        supporting_sources=[
            SourceReference(
                actor_id=actor_id,
                corpus_id=corpus_id,
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-11T00:00:00+00:00",
    )
    input_payload: dict[str, Any] = {
        "mode": "retrieval_log",
        "character_name": character_name,
        "actor_id": actor_id,
        "scene_id": scene_id,
        "scene": scene,
    }
    if based_on_character is not None:
        input_payload["based_on_character"] = based_on_character
    path.write_text(
        json.dumps(
            {
                "run_type": "rehearsal_post_read",
                "post_read_info": {
                    "input": input_payload,
                },
                "instruction": instruction.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    return instruction


def _install_chat(monkeypatch, captured: dict[str, list[Any]]) -> None:
    replies = [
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
        def __init__(self, content: str, proposed_conversation_item: str) -> None:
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
            content, proposed_conversation_item = replies[
                len(captured[self.model]) - 1
            ]
            return FakeResponse(content, proposed_conversation_item)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)


def test_load_take_input_from_two_post_read_logs(tmp_path):
    first_path = tmp_path / "fekla.json"
    second_path = tmp_path / "molo.json"
    first_instruction = _post_read_log(
        first_path,
        actor_id="actor-fekla",
        character_name="Fekla",
        based_on_character="Olenka",
        corpus_id="chekhov",
    )
    second_instruction = _post_read_log(
        second_path,
        actor_id="actor-molo",
        character_name="Papa Molo",
        based_on_character=None,
        corpus_id="doyle",
    )

    take_input = load_take_input_from_post_read_logs([first_path, second_path])

    assert take_input.input_mode == "post_read_logs"
    assert take_input.post_read_log_paths == [str(first_path), str(second_path)]
    assert take_input.scene.scene_id == "scene-room"
    assert take_input.scene.premise == "Two people clear a room after a death."
    assert [actor.actor_id for actor in take_input.actors] == [
        "actor-fekla",
        "actor-molo",
    ]
    assert [actor.character_name for actor in take_input.actors] == [
        "Fekla",
        "Papa Molo",
    ]
    assert [actor.based_on_character for actor in take_input.actors] == [
        "Olenka",
        "Papa Molo",
    ]
    assert [actor.source_corpus_id for actor in take_input.actors] == [
        "chekhov",
        "doyle",
    ]
    assert take_input.instructions == [first_instruction, second_instruction]


def test_take_experiment_runs_take_from_post_read_logs(tmp_path, monkeypatch):
    _write_prompt(tmp_path)
    first_path = tmp_path / "fekla.json"
    second_path = tmp_path / "molo.json"
    _post_read_log(
        first_path,
        actor_id="actor-fekla",
        character_name="Fekla",
        based_on_character="Olenka",
        corpus_id="chekhov",
    )
    _post_read_log(
        second_path,
        actor_id="actor-molo",
        character_name="Papa Molo",
        based_on_character="Holmes",
        corpus_id="doyle",
    )
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    take_input = load_take_input_from_post_read_logs(
        [first_path, second_path],
        scene_text="A fresh scene supplied to the take runner.",
    )

    experiment = build_take_experiment(
        take_input=take_input,
        max_turns=3,
        settings=_settings(tmp_path),
    )
    output = build_take_output(experiment)
    messages = cast(list[Any], captured["actor-model"][2])

    assert default_take_runs_dir(_settings(tmp_path)) == (
        tmp_path / "runs" / "take"
    )
    assert output["run_type"] == "take"
    assert output["take_info"]["input"]["max_turns"] == 3
    assert output["take_info"]["input"]["scene_id"] == "scene-room"
    assert output["take_info"]["input"]["scene"] == (
        "A fresh scene supplied to the take runner."
    )
    assert output["take_info"]["input"]["post_read_log_paths"] == [
        str(first_path),
        str(second_path),
    ]
    assert output["take_result"]["scene_id"] == "scene-room"
    assert [entry["character_name"] for entry in output["take_result"]["recent_dialogue"]] == [
        "Fekla",
        "Papa Molo",
        "Fekla",
    ]
    assert output["take_result"]["recent_dialogue"][2]["turn"]["line"] == (
        "Then give me one minute."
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
    assert "1. Fekla" in messages[1].content
    assert "premise: A fresh scene supplied to the take runner." in (
        messages[1].content
    )
    assert "proposed_conversation_item:" in messages[1].content
    assert "the pocket watch" in messages[1].content
    assert "LINE: We cannot throw that away." in messages[1].content
    assert "2. Papa Molo" in messages[1].content
    assert "ACTION: checks his watch" in messages[1].content


def test_take_log_payload_keeps_result_nested():
    payload = build_take_log_payload(
        TakeExperiment(
            take_info={"input": {"mode": "post_read_logs"}},
            take_result=TakeResult(
                scene_id="scene-room",
                max_turns=1,
                turns=[
                    ActorTurn(
                        raw_reply="ACTION: [none]\nLINE: [silence]",
                        action="[none]",
                        line="[silence]",
                    )
                ],
                recent_dialogue=[
                    RecentDialogueEntry(
                        dialogue_number=1,
                        actor_id="actor-fekla",
                        character_name="Fekla",
                        turn=ActorTurn(
                            raw_reply="ACTION: [none]\nLINE: [silence]",
                            action="[none]",
                            line="[silence]",
                        ),
                    )
                ],
            ),
        )
    )

    assert payload["run_type"] == "take"
    assert payload["take_info"]["input"]["mode"] == "post_read_logs"
    assert "recent_dialogue" not in payload


def test_parse_actor_llm_settings_json_returns_mapping(tmp_path):
    prompt_a = tmp_path / "prompts" / "a.md"
    raw = json.dumps(
        {
            "actor-a": {
                "model": "model-a",
                "temperature": 0.4,
                "max_tokens": 500,
                "prompt_path": str(prompt_a),
                "reasoning": {"effort": "low"},
            }
        }
    )

    parsed = parse_actor_llm_settings_json(raw)

    assert parsed == {
        "actor-a": LLMSettings(
            model="model-a",
            temperature=0.4,
            max_tokens=500,
            prompt_path=prompt_a,
            reasoning={"effort": "low"},
        )
    }


def test_take_info_logs_effective_llm_settings_for_every_actor(
    tmp_path, monkeypatch
):
    _write_prompt(tmp_path)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    _post_read_log(
        first_path,
        actor_id="actor-fekla",
        character_name="Fekla",
        based_on_character="Olenka",
        corpus_id="chekhov",
    )
    _post_read_log(
        second_path,
        actor_id="actor-molo",
        character_name="Papa Molo",
        based_on_character="Holmes",
        corpus_id="doyle",
    )
    captured: dict[str, list[Any]] = {}
    _install_chat(monkeypatch, captured)
    take_input = load_take_input_from_post_read_logs([first_path, second_path])
    take_input.actors[0].llm_settings = LLMSettings(temperature=0.45)

    experiment = build_take_experiment(
        take_input=take_input,
        max_turns=2,
        actor_llm_settings={
            "actor-molo": LLMSettings(
                model="actor-override",
                max_tokens=300,
                reasoning={"effort": "low"},
            )
        },
        settings=_settings(tmp_path),
    )

    llm_info = experiment.take_info["llm"]
    assert llm_info["actor_effective"] == {
        "actor-fekla": {
            "model": "actor-model",
            "temperature": 0.45,
            "max_tokens": 800,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": None,
        },
        "actor-molo": {
            "model": "actor-override",
            "temperature": 0.2,
            "max_tokens": 300,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": {"effort": "low"},
        },
    }
    assert llm_info["actor_overrides"] == {
        "actor-molo": {
            "model": "actor-override",
            "temperature": 0.2,
            "max_tokens": 300,
            "prompt_path": str(tmp_path / "prompts" / "take_actor_prompt.md"),
            "reasoning": {"effort": "low"},
        }
    }
