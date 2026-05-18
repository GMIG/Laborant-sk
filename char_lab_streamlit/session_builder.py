from __future__ import annotations

from dataclasses import dataclass

from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import ActorConfig, CoreSession, LLMSettings, Scene

from char_lab_streamlit.constants import ACTOR_1_ID, ACTOR_2_ID, SCENE_ID, SESSION_ID


@dataclass(frozen=True)
class ActorSetup:
    character_name: str
    based_on_character: str
    source_corpus_id: str
    model: str


@dataclass(frozen=True)
class CharLabSetup:
    actor_1: ActorSetup
    actor_2: ActorSetup
    scene_description: str
    max_turns: int


def validate_setup(setup: CharLabSetup) -> list[str]:
    errors: list[str] = []
    for label, actor in (
        ("Character 1", setup.actor_1),
        ("Character 2", setup.actor_2),
    ):
        if not actor.character_name.strip():
            errors.append(f"{label} character name is required.")
        if not actor.based_on_character.strip():
            errors.append(f"{label} based-on character is required.")
        if not actor.source_corpus_id.strip():
            errors.append(f"{label} corpus id is required.")
        if not actor.model.strip():
            errors.append(f"{label} model is required.")
    if not setup.scene_description.strip():
        errors.append("Scene description is required.")
    if setup.max_turns < 1:
        errors.append("Max turns must be greater than zero.")
    return errors


def build_core_session(setup: CharLabSetup, settings: Settings) -> CoreSession:
    errors = validate_setup(setup)
    if errors:
        raise ValueError(" ".join(errors))

    return CoreSession(
        session_id=SESSION_ID,
        scene=Scene(
            scene_id=SCENE_ID,
            description=setup.scene_description.strip(),
        ),
        actors=[
            _build_actor(ACTOR_1_ID, setup.actor_1, settings),
            _build_actor(ACTOR_2_ID, setup.actor_2, settings),
        ],
        default_max_turns=setup.max_turns,
        rehearsal_top_k=settings.rehearsal_retrieval_top_k,
    )


def _build_actor(
    actor_id: str,
    actor: ActorSetup,
    settings: Settings,
) -> ActorConfig:
    return ActorConfig(
        actor_id=actor_id,
        character_name=actor.character_name.strip(),
        based_on_character=actor.based_on_character.strip(),
        source_corpus_id=actor.source_corpus_id.strip(),
        llm_settings=_actor_llm_settings(actor.model, settings),
    )


def _actor_llm_settings(model: str, settings: Settings) -> LLMSettings:
    return settings.actor_turn.model_copy(update={"model": model.strip()})
