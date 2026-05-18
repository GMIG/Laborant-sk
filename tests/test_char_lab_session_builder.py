from __future__ import annotations

import pytest

from char_lab_streamlit.constants import ACTOR_1_ID, ACTOR_2_ID, SCENE_ID, SESSION_ID
from char_lab_streamlit.session_builder import (
    ActorSetup,
    CharLabSetup,
    build_core_session,
    validate_setup,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import LLMSettings


def _settings() -> Settings:
    return Settings(
        actor_turn=LLMSettings(
            model="openai/gpt-4.1-mini",
            temperature=0.4,
            max_tokens=700,
        ),
        rehearsal_retrieval_top_k=5,
    )


def _setup() -> CharLabSetup:
    return CharLabSetup(
        actor_1=ActorSetup(
            character_name="Fekla",
            based_on_character="Olenka",
            source_corpus_id="chekhov",
            model="openai/gpt-4o-mini",
        ),
        actor_2=ActorSetup(
            character_name="Papa Molo",
            based_on_character="Sherlock Holmes",
            source_corpus_id="doyle",
            model="openai/gpt-4o",
        ),
        scene_description="Two people clear a room after a death.",
        max_turns=6,
    )


def test_build_core_session_uses_stable_ids_and_setup_values() -> None:
    session = build_core_session(_setup(), _settings())

    assert session.session_id == SESSION_ID
    assert session.scene.scene_id == SCENE_ID
    assert session.scene.description == "Two people clear a room after a death."
    assert session.default_max_turns == 6
    assert session.rehearsal_top_k == 5
    assert [actor.actor_id for actor in session.actors] == [ACTOR_1_ID, ACTOR_2_ID]
    assert [actor.character_name for actor in session.actors] == [
        "Fekla",
        "Papa Molo",
    ]
    assert [actor.based_on_character for actor in session.actors] == [
        "Olenka",
        "Sherlock Holmes",
    ]
    assert [actor.source_corpus_id for actor in session.actors] == [
        "chekhov",
        "doyle",
    ]


def test_build_core_session_preserves_actor_model_settings() -> None:
    session = build_core_session(_setup(), _settings())

    assert session.actors[0].llm_settings == LLMSettings(
        model="openai/gpt-4o-mini",
        temperature=0.4,
        max_tokens=700,
    )
    assert session.actors[1].llm_settings == LLMSettings(
        model="openai/gpt-4o",
        temperature=0.4,
        max_tokens=700,
    )


def test_validate_setup_reports_required_fields() -> None:
    setup = CharLabSetup(
        actor_1=ActorSetup("", "", "", ""),
        actor_2=ActorSetup("Papa", "Holmes", "doyle", "openai/gpt-4o"),
        scene_description=" ",
        max_turns=0,
    )

    errors = validate_setup(setup)

    assert errors == [
        "Character 1 character name is required.",
        "Character 1 based-on character is required.",
        "Character 1 corpus id is required.",
        "Character 1 model is required.",
        "Scene description is required.",
        "Max turns must be greater than zero.",
    ]


def test_build_core_session_rejects_invalid_setup() -> None:
    setup = CharLabSetup(
        actor_1=ActorSetup("Fekla", "Olenka", "chekhov", "openai/gpt-4o"),
        actor_2=ActorSetup("Papa", "Holmes", "doyle", "openai/gpt-4o"),
        scene_description="",
        max_turns=1,
    )

    with pytest.raises(ValueError, match="Scene description is required"):
        build_core_session(setup, _settings())
