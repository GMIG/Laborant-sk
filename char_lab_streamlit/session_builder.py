from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    CoreSession,
    DirectorConfig,
    LLMSettings,
    Scene,
)

from char_lab_streamlit.constants import (
    ACTOR_1_ID,
    ACTOR_2_ID,
    PROVIDER_OPTIONS,
    SCENE_ID,
    SESSION_ID,
)


@dataclass(frozen=True)
class EditableSessionConfig:
    session_id: str
    scene: Scene
    actors: list[ActorConfig]
    director: DirectorConfig | None
    default_max_turns: int
    rehearsal_top_k: int | None
    rehearsal_evidence_category_count: int | None


def default_editable_config(settings: Settings, corpus_ids: list[str]) -> EditableSessionConfig:
    first_corpus = corpus_ids[0] if corpus_ids else ""
    second_corpus = corpus_ids[1] if len(corpus_ids) > 1 else first_corpus
    return EditableSessionConfig(
        session_id=SESSION_ID,
        scene=Scene(
            scene_id=SCENE_ID,
            description=(
                "Two people must clear out someone else's room after the owner's "
                "death. One wants to preserve the belongings. The other must empty "
                "the room by evening."
            ),
        ),
        actors=[
            ActorConfig(
                actor_id=ACTOR_1_ID,
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id=first_corpus,
                llm_settings=_default_actor_llm_settings(settings),
            ),
            ActorConfig(
                actor_id=ACTOR_2_ID,
                character_name="Papa Molo",
                based_on_character="Sherlock Holmes",
                source_corpus_id=second_corpus,
                llm_settings=_default_actor_llm_settings(settings),
            ),
        ],
        director=None,
        default_max_turns=6,
        rehearsal_top_k=settings.rehearsal_retrieval_top_k,
        rehearsal_evidence_category_count=settings.rehearsal_pre_read_query_count,
    )


def editable_config_from_session(session: CoreSession) -> EditableSessionConfig:
    if len(session.actors) != 2:
        raise ValueError("Char Lab supports saved sessions with exactly two actors.")
    return EditableSessionConfig(
        session_id=session.session_id,
        scene=session.scene.model_copy(deep=True),
        actors=[actor.model_copy(deep=True) for actor in session.actors],
        director=(
            session.director.model_copy(deep=True)
            if session.director is not None
            else None
        ),
        default_max_turns=session.default_max_turns or 1,
        rehearsal_top_k=session.rehearsal_top_k,
        rehearsal_evidence_category_count=session.rehearsal_evidence_category_count,
    )


def validate_editable_config(config: EditableSessionConfig) -> list[str]:
    errors: list[str] = []
    if not config.session_id.strip():
        errors.append("Session id is required.")
    if not config.scene.scene_id.strip():
        errors.append("Scene id is required.")
    if not config.scene.description.strip():
        errors.append("Scene description is required.")
    if config.default_max_turns < 1:
        errors.append("Max turns must be greater than zero.")
    if config.rehearsal_top_k is not None and config.rehearsal_top_k < 1:
        errors.append("Rehearsal top k must be greater than zero.")
    if (
        config.rehearsal_evidence_category_count is not None
        and config.rehearsal_evidence_category_count < 1
    ):
        errors.append("Rehearsal evidence category count must be greater than zero.")
    if len(config.actors) != 2:
        errors.append("Exactly two actors are required.")

    actor_ids: list[str] = []
    for index, actor in enumerate(config.actors, start=1):
        label = f"Actor {index}"
        if not actor.actor_id.strip():
            errors.append(f"{label} actor id is required.")
        actor_ids.append(actor.actor_id.strip())
        if not actor.character_name.strip():
            errors.append(f"{label} character name is required.")
        if not actor.based_on_character.strip():
            errors.append(f"{label} based-on character is required.")
        if not actor.source_corpus_id.strip():
            errors.append(f"{label} corpus id is required.")
        llm_settings = actor.llm_settings
        if llm_settings is None or not (llm_settings.model or "").strip():
            errors.append(f"{label} model is required.")
        if (
            llm_settings is not None
            and llm_settings.provider is not None
            and llm_settings.provider not in PROVIDER_OPTIONS
        ):
            errors.append(f"{label} provider is invalid.")
        reasoning = llm_settings.reasoning if llm_settings is not None else None
        if reasoning is not None and not isinstance(reasoning, dict):
            errors.append(f"{label} reasoning must be a JSON object or null.")

    non_empty_actor_ids = [actor_id for actor_id in actor_ids if actor_id]
    if len(set(non_empty_actor_ids)) != len(non_empty_actor_ids):
        errors.append("Actor ids must be unique.")

    if config.director is not None and not config.director.director_id.strip():
        errors.append("Director id is required when director config is enabled.")

    return errors


def build_core_session(
    config: EditableSessionConfig,
    settings: Settings | None = None,
) -> CoreSession:
    errors = validate_editable_config(config)
    if errors:
        raise ValueError(" ".join(errors))

    rehearsal_top_k = (
        config.rehearsal_top_k
        if config.rehearsal_top_k is not None
        else settings.rehearsal_retrieval_top_k
        if settings is not None
        else None
    )
    rehearsal_evidence_category_count = (
        config.rehearsal_evidence_category_count
        if config.rehearsal_evidence_category_count is not None
        else settings.rehearsal_pre_read_query_count
        if settings is not None
        else None
    )
    return CoreSession(
        session_id=config.session_id.strip(),
        status="draft",
        scene=_clean_scene(config.scene),
        actors=[_clean_actor(actor) for actor in config.actors],
        director=(
            _clean_director(config.director)
            if config.director is not None
            else None
        ),
        default_max_turns=config.default_max_turns,
        rehearsal_top_k=rehearsal_top_k,
        rehearsal_evidence_category_count=rehearsal_evidence_category_count,
        created_at=_utc_now(),
        updated_at=None,
    )


def resume_core_session(
    loaded_session: CoreSession,
    config: EditableSessionConfig,
) -> CoreSession:
    errors = validate_editable_config(config)
    if errors:
        raise ValueError(" ".join(errors))
    return loaded_session.model_copy(
        update={
            "session_id": config.session_id.strip(),
            "scene": _clean_scene(config.scene),
            "actors": [_clean_actor(actor) for actor in config.actors],
            "director": (
                _clean_director(config.director)
                if config.director is not None
                else None
            ),
            "default_max_turns": config.default_max_turns,
            "rehearsal_top_k": config.rehearsal_top_k,
            "rehearsal_evidence_category_count": config.rehearsal_evidence_category_count,
        },
        deep=True,
    )


def loaded_session_summary(session: CoreSession, source_path: Path | str) -> dict[str, str]:
    latest_take_count = (
        len(session.latest_take_result.recent_dialogue)
        if session.latest_take_result is not None
        else 0
    )
    return {
        "source": str(source_path),
        "status": session.status,
        "created_at": session.created_at or "",
        "updated_at": session.updated_at or "",
        "rehearsal_result_count": str(len(session.rehearsal_results)),
        "rehearsal_save_path_count": str(len(session.rehearsal_save_paths)),
        "latest_take_turn_count": str(latest_take_count),
        "latest_director_instruction": session.latest_director_instruction,
    }


def _default_actor_llm_settings(settings: Settings) -> LLMSettings:
    return settings.actor_turn.model_copy(deep=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_scene(scene: Scene) -> Scene:
    return scene.model_copy(
        update={
            "scene_id": scene.scene_id.strip(),
            "description": scene.description.strip(),
            "stage_description": _optional_str(scene.stage_description),
            "surroundings": _optional_str(scene.surroundings),
            "premise": _optional_str(scene.premise),
            "initial_conversation_item": _optional_str(
                scene.initial_conversation_item
            ),
        },
        deep=True,
    )


def _clean_actor(actor: ActorConfig) -> ActorConfig:
    return actor.model_copy(
        update={
            "actor_id": actor.actor_id.strip(),
            "character_name": actor.character_name.strip(),
            "based_on_character": actor.based_on_character.strip(),
            "source_corpus_id": actor.source_corpus_id.strip(),
            "llm_settings": _clean_llm_settings(actor.llm_settings),
        },
        deep=True,
    )


def _clean_llm_settings(settings: LLMSettings | None) -> LLMSettings:
    source = settings or LLMSettings()
    return source.model_copy(
        update={
            "provider": source.provider,
            "model": _optional_str(source.model),
            "prompt_path": _optional_path(source.prompt_path),
        },
        deep=True,
    )


def _clean_director(director: DirectorConfig) -> DirectorConfig:
    return director.model_copy(
        update={
            "director_id": director.director_id.strip(),
            "model_name": _optional_str(director.model_name),
        },
        deep=True,
    )


def _optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _optional_path(value: Path | str | None) -> Path | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return Path(stripped) if stripped else None


def json_error(field_name: str, detail: str) -> str:
    return f"{field_name} must be valid JSON: {detail}"


def ensure_json_object_or_null(field_name: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object or null.")
    return value


def ensure_json_string_list(field_name: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a JSON array of strings.")
    return value
