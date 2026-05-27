from __future__ import annotations

from pathlib import Path

import pytest

from char_lab_streamlit.constants import ACTOR_1_ID, ACTOR_2_ID, SCENE_ID, SESSION_ID
from char_lab_streamlit.session_builder import (
    EditableSessionConfig,
    build_core_session,
    default_editable_config,
    editable_config_from_session,
    resume_core_session,
    validate_editable_config,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    CoreSession,
    DirectorConfig,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    SourceReference,
    TakeResult,
)


def _settings() -> Settings:
    return Settings(
        actor_turn=LLMSettings(
            model="openai/gpt-4.1-mini",
            temperature=0.4,
            max_tokens=700,
            prompt_path=Path("prompts/take_actor_prompt.md"),
            reasoning={"effort": "low"},
        ),
        rehearsal_retrieval_top_k=5,
    )


def _config() -> EditableSessionConfig:
    return EditableSessionConfig(
        session_id="session-a",
        scene=Scene(
            scene_id="scene-a",
            description="Two people clear a room after a death.",
            stage_description="A cramped bedroom.",
            surroundings="Boxes and dust.",
            premise="The room must be emptied.",
            initial_conversation_item="a locked drawer",
            constraints=["No narration", "Two turns minimum"],
        ),
        actors=[
            ActorConfig(
                actor_id="actor_a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
                llm_settings=LLMSettings(
                    provider="ollama",
                    model="openai/gpt-4o-mini",
                    temperature=0.3,
                    max_tokens=500,
                    prompt_path=Path("prompts/take_actor_prompt.md"),
                    reasoning={"mode": "brief"},
                ),
            ),
            ActorConfig(
                actor_id="actor_b",
                character_name="Papa Molo",
                based_on_character="Sherlock Holmes",
                source_corpus_id="doyle",
                llm_settings=LLMSettings(
                    model="openai/gpt-4o",
                    temperature=0.5,
                    max_tokens=650,
                    prompt_path=Path("prompts/take_actor_prompt.md"),
                    reasoning=None,
                ),
            ),
        ],
        director=DirectorConfig(
            director_id="director",
            model_name="openai/gpt-4o-mini",
            temperature=0.1,
        ),
        default_max_turns=6,
        rehearsal_top_k=4,
        rehearsal_evidence_category_count=3,
    )


def test_default_editable_config_uses_stable_ids_and_defaults() -> None:
    config = default_editable_config(_settings(), ["chekhov", "doyle"])

    assert config.session_id == SESSION_ID
    assert config.scene.scene_id == SCENE_ID
    assert config.default_max_turns == 6
    assert config.rehearsal_top_k == 5
    assert config.rehearsal_evidence_category_count == 3
    assert [actor.actor_id for actor in config.actors] == [ACTOR_1_ID, ACTOR_2_ID]
    assert [actor.source_corpus_id for actor in config.actors] == [
        "chekhov",
        "doyle",
    ]
    assert config.actors[0].llm_settings == _settings().actor_turn


def test_build_core_session_round_trips_editable_domain_fields() -> None:
    session = build_core_session(_config(), _settings())

    assert session.session_id == "session-a"
    assert session.status == "draft"
    assert session.scene == _config().scene
    assert session.actors == _config().actors
    assert session.actors[0].llm_settings is not None
    assert session.actors[0].llm_settings.provider == "ollama"
    assert session.director == _config().director
    assert session.default_max_turns == 6
    assert session.rehearsal_top_k == 4
    assert session.rehearsal_evidence_category_count == 3
    assert session.rehearsal_results == []
    assert session.rehearsal_save_paths == []
    assert session.latest_take_result is None
    assert session.latest_director_instruction == ""
    assert session.created_at is not None


def test_validate_editable_config_reports_required_and_duplicate_actor_fields() -> None:
    config = EditableSessionConfig(
        session_id="",
        scene=Scene(scene_id="", description=""),
        actors=[
            ActorConfig(
                actor_id="same",
                character_name="",
                based_on_character="",
                source_corpus_id="",
                llm_settings=LLMSettings(model=""),
            ),
            ActorConfig(
                actor_id="same",
                character_name="Papa",
                based_on_character="Holmes",
                source_corpus_id="doyle",
                llm_settings=LLMSettings(model="openai/gpt-4o"),
            ),
        ],
        director=DirectorConfig(director_id=""),
        default_max_turns=0,
        rehearsal_top_k=0,
        rehearsal_evidence_category_count=0,
    )

    errors = validate_editable_config(config)

    assert errors == [
        "Session id is required.",
        "Scene id is required.",
        "Scene description is required.",
        "Max turns must be greater than zero.",
        "Rehearsal top k must be greater than zero.",
        "Rehearsal evidence category count must be greater than zero.",
        "Actor 1 character name is required.",
        "Actor 1 based-on character is required.",
        "Actor 1 corpus id is required.",
        "Actor 1 model is required.",
        "Actor ids must be unique.",
        "Director id is required when director config is enabled.",
    ]


def test_build_core_session_rejects_invalid_editable_config() -> None:
    config = _config()
    config.scene.description = ""

    with pytest.raises(ValueError, match="Scene description is required"):
        build_core_session(config, _settings())


def test_editable_config_from_session_requires_exactly_two_actors() -> None:
    session = CoreSession(
        session_id="session",
        scene=Scene(scene_id="scene", description="Scene."),
        actors=[
            ActorConfig(
                actor_id="actor",
                character_name="A",
                based_on_character="B",
                source_corpus_id="corpus",
                llm_settings=LLMSettings(model="openai/gpt-4o"),
            )
        ],
    )

    with pytest.raises(ValueError, match="exactly two actors"):
        editable_config_from_session(session)


def test_resume_core_session_patches_editable_fields() -> None:
    loaded = CoreSession(
        session_id="loaded",
        status="ready",
        scene=Scene(scene_id="old-scene", description="Old scene."),
        actors=[
            ActorConfig(
                actor_id="old-a",
                character_name="Old A",
                based_on_character="Old",
                source_corpus_id="old-corpus",
                llm_settings=LLMSettings(model="openai/gpt-4o"),
            ),
            ActorConfig(
                actor_id="old-b",
                character_name="Old B",
                based_on_character="Old",
                source_corpus_id="old-corpus",
                llm_settings=LLMSettings(model="openai/gpt-4o"),
            ),
        ],
        default_max_turns=2,
        rehearsal_top_k=1,
        rehearsal_evidence_category_count=1,
    )

    resumed = resume_core_session(loaded, _config())

    assert resumed.session_id == "session-a"
    assert resumed.scene == _config().scene
    assert resumed.actors == _config().actors
    assert resumed.director == _config().director
    assert resumed.default_max_turns == 6
    assert resumed.rehearsal_top_k == 4
    assert resumed.rehearsal_evidence_category_count == 3


def test_resume_core_session_preserves_runtime_artifacts() -> None:
    loaded = CoreSession(
        session_id="loaded",
        status="take_completed",
        scene=Scene(scene_id="old-scene", description="Old scene."),
        actors=_config().actors,
        rehearsal_results=[
            ActorRehearsalResult(
                actor_id="actor_a",
                source_corpus_id="chekhov",
                status="legacy_instruction_only",
                post_read_instruction=ActorRehearsalInstruction(
                    instruction_id="instruction",
                    instruction="Use pressure.",
                    supporting_sources=[
                        SourceReference(
                            actor_id="actor_a",
                            corpus_id="chekhov",
                            chunk_id="chunk_1",
                        )
                    ],
                    created_at="2026-05-18T10:00:00Z",
                ),
            )
        ],
        rehearsal_save_paths=["runs/rehearsal.json"],
        latest_director_instruction="Keep going.",
        latest_take_result=TakeResult(
            scene_id="old-scene",
            max_turns=1,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id="actor_a",
                    character_name="Fekla",
                    turn=ActorTurn(raw_reply="Raw", action="", line="Line."),
                )
            ],
        ),
        created_at="2026-05-18T10:00:00Z",
        updated_at="2026-05-18T10:30:00Z",
    )

    resumed = resume_core_session(loaded, _config())

    assert resumed.status == "take_completed"
    assert resumed.rehearsal_results == loaded.rehearsal_results
    assert resumed.rehearsal_save_paths == ["runs/rehearsal.json"]
    assert resumed.latest_director_instruction == "Keep going."
    assert resumed.latest_take_result == loaded.latest_take_result
    assert resumed.created_at == "2026-05-18T10:00:00Z"
    assert resumed.updated_at == "2026-05-18T10:30:00Z"
