from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from storylab.rag_lab.config import Settings
from storylab.rag_lab.corpus_registry import CorpusInfo
from storylab.rag_lab.models import (
    ActorConfig,
    CoreSession,
    DirectorConfig,
    LLMSettings,
    LLMProvider,
    RecentDialogueEntry,
    Scene,
    SessionStatus,
)
from storylab.rag_lab.producer_agent import ProducerAgent
from storylab.rag_lab.runtime_logging import log_config_ready
from storylab.rag_lab.session_service import SessionService

from char_lab_streamlit.constants import MODEL_OPTIONS, PROVIDER_OPTIONS
from char_lab_streamlit.session_builder import (
    EditableSessionConfig,
    build_core_session,
    default_editable_config,
    editable_config_from_session,
    ensure_json_object_or_null,
    ensure_json_string_list,
    json_error,
    loaded_session_summary,
    resume_core_session,
    validate_editable_config,
)


LOCKED_KEY = "char_lab_setup_locked"
SESSION_KEY = "char_lab_session"
SERVICE_KEY = "char_lab_session_service"
AGENT_KEY = "char_lab_producer_agent"
CHAT_KEY = "char_lab_chat"
LIVE_DIALOGUE_KEY = "char_lab_live_dialogue"
RUNTIME_ERROR_KEY = "char_lab_runtime_error"
PENDING_DIRECTOR_KEY = "char_lab_pending_director_instruction"
INVOCATION_PENDING_KEY = "char_lab_invocation_pending"
INVOCATION_THREAD_KEY = "char_lab_invocation_thread"
INVOCATION_QUEUE_KEY = "char_lab_invocation_queue"
LOADED_SESSION_PATH_KEY = "char_lab_loaded_session_path"
LOADED_SESSION_KEY = "char_lab_loaded_session"
LOADED_SESSION_SUMMARY_KEY = "char_lab_loaded_session_summary"
SAVED_SESSION_SELECT_KEY = "char_lab_saved_session_select"

SESSION_ID_KEY = "char_lab_session_id"
SCENE_ID_KEY = "char_lab_scene_id"
SCENE_DESCRIPTION_KEY = "char_lab_scene_description"
SCENE_STAGE_DESCRIPTION_KEY = "char_lab_scene_stage_description"
SCENE_SURROUNDINGS_KEY = "char_lab_scene_surroundings"
SCENE_PREMISE_KEY = "char_lab_scene_premise"
SCENE_INITIAL_ITEM_KEY = "char_lab_scene_initial_item"
SCENE_CONSTRAINTS_KEY = "char_lab_scene_constraints"
DIRECTOR_ENABLED_KEY = "char_lab_director_enabled"
DIRECTOR_ID_KEY = "char_lab_director_id"
DIRECTOR_MODEL_KEY = "char_lab_director_model"
DIRECTOR_TEMPERATURE_KEY = "char_lab_director_temperature"
MAX_TURNS_KEY = "char_lab_max_turns"
REHEARSAL_TOP_K_KEY = "char_lab_rehearsal_top_k"
REHEARSAL_EVIDENCE_CATEGORY_COUNT_KEY = "char_lab_rehearsal_evidence_category_count"

ACTOR_1_ID_KEY = "char_lab_actor_1_id"
ACTOR_1_NAME_KEY = "char_lab_actor_1_name"
ACTOR_1_BASED_ON_KEY = "char_lab_actor_1_based_on"
ACTOR_1_CORPUS_KEY = "char_lab_actor_1_corpus"
ACTOR_1_PROVIDER_KEY = "char_lab_actor_1_provider"
ACTOR_1_MODEL_KEY = "char_lab_actor_1_model"
ACTOR_1_TEMPERATURE_KEY = "char_lab_actor_1_temperature"
ACTOR_1_MAX_TOKENS_KEY = "char_lab_actor_1_max_tokens"
ACTOR_1_PROMPT_PATH_KEY = "char_lab_actor_1_prompt_path"
ACTOR_1_REASONING_KEY = "char_lab_actor_1_reasoning"
ACTOR_2_ID_KEY = "char_lab_actor_2_id"
ACTOR_2_NAME_KEY = "char_lab_actor_2_name"
ACTOR_2_BASED_ON_KEY = "char_lab_actor_2_based_on"
ACTOR_2_CORPUS_KEY = "char_lab_actor_2_corpus"
ACTOR_2_PROVIDER_KEY = "char_lab_actor_2_provider"
ACTOR_2_MODEL_KEY = "char_lab_actor_2_model"
ACTOR_2_TEMPERATURE_KEY = "char_lab_actor_2_temperature"
ACTOR_2_MAX_TOKENS_KEY = "char_lab_actor_2_max_tokens"
ACTOR_2_PROMPT_PATH_KEY = "char_lab_actor_2_prompt_path"
ACTOR_2_REASONING_KEY = "char_lab_actor_2_reasoning"


def initialize_state(
    session_state: dict[str, Any],
    settings: Settings,
    corpus_infos: list[CorpusInfo],
) -> None:
    session_state.setdefault(LOCKED_KEY, False)
    session_state.setdefault(CHAT_KEY, [])
    session_state.setdefault(LIVE_DIALOGUE_KEY, [])
    session_state.setdefault(RUNTIME_ERROR_KEY, "")
    session_state.setdefault(PENDING_DIRECTOR_KEY, "")
    session_state.setdefault(INVOCATION_PENDING_KEY, False)
    session_state.setdefault(INVOCATION_THREAD_KEY, None)
    session_state.setdefault(INVOCATION_QUEUE_KEY, None)
    session_state.setdefault(LOADED_SESSION_PATH_KEY, "")
    session_state.setdefault(LOADED_SESSION_SUMMARY_KEY, {})
    _initialize_setup_values(session_state, settings, corpus_infos)


def _initialize_setup_values(
    session_state: dict[str, Any],
    settings: Settings,
    corpus_infos: list[CorpusInfo],
) -> None:
    corpus_ids = [info.corpus_id for info in corpus_infos]
    config = default_editable_config(settings, corpus_ids)
    for key, value in _form_values_from_config(config).items():
        session_state.setdefault(key, value)


def saved_session_paths(settings: Settings) -> list[Path]:
    sessions_dir = settings.runs_dir / "sessions"
    if not sessions_dir.exists():
        return []
    return sorted(
        [path for path in sessions_dir.glob("*.json") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def load_session_file_into_form(
    session_state: dict[str, Any],
    settings: Settings,
    path: Path | str,
) -> None:
    session_path = Path(path)
    phase = _session_phase_from_file(session_path)
    service = SessionService(settings=settings)
    loaded_session = service.create_from_json_file(session_path, phase=phase)
    config = editable_config_from_session(loaded_session)
    populate_form_from_config(session_state, config)
    session_state[LOADED_SESSION_KEY] = loaded_session
    session_state[LOADED_SESSION_PATH_KEY] = str(session_path)
    session_state[LOADED_SESSION_SUMMARY_KEY] = loaded_session_summary(
        loaded_session,
        session_path,
    )
    session_state[RUNTIME_ERROR_KEY] = ""


def clear_loaded_session(session_state: dict[str, Any]) -> None:
    session_state.pop(LOADED_SESSION_KEY, None)
    session_state[LOADED_SESSION_PATH_KEY] = ""
    session_state[LOADED_SESSION_SUMMARY_KEY] = {}


def _session_phase_from_file(path: Path) -> SessionStatus:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("session file must be a JSON object")
    status = payload.get("status")
    if status not in ("draft", "ready", "take_completed"):
        raise ValueError("session status must be draft, ready, or take_completed")
    return cast(SessionStatus, status)


def populate_form_from_config(
    session_state: dict[str, Any],
    config: EditableSessionConfig,
) -> None:
    session_state.update(_form_values_from_config(config))


def _form_values_from_config(config: EditableSessionConfig) -> dict[str, Any]:
    actor_1, actor_2 = config.actors
    return {
        SESSION_ID_KEY: config.session_id,
        SCENE_ID_KEY: config.scene.scene_id,
        SCENE_DESCRIPTION_KEY: config.scene.description,
        SCENE_STAGE_DESCRIPTION_KEY: config.scene.stage_description or "",
        SCENE_SURROUNDINGS_KEY: config.scene.surroundings or "",
        SCENE_PREMISE_KEY: config.scene.premise or "",
        SCENE_INITIAL_ITEM_KEY: config.scene.initial_conversation_item or "",
        SCENE_CONSTRAINTS_KEY: _json_text(config.scene.constraints),
        DIRECTOR_ENABLED_KEY: config.director is not None,
        DIRECTOR_ID_KEY: config.director.director_id if config.director else "director",
        DIRECTOR_MODEL_KEY: config.director.model_name if config.director else "",
        DIRECTOR_TEMPERATURE_KEY: _optional_number_text(
            config.director.temperature if config.director else None
        ),
        MAX_TURNS_KEY: config.default_max_turns,
        REHEARSAL_TOP_K_KEY: _optional_number_text(config.rehearsal_top_k),
        REHEARSAL_EVIDENCE_CATEGORY_COUNT_KEY: _optional_number_text(
            config.rehearsal_evidence_category_count
        ),
        **_actor_form_values("1", actor_1),
        **_actor_form_values("2", actor_2),
    }


def _actor_form_values(prefix: str, actor: ActorConfig) -> dict[str, Any]:
    settings = actor.llm_settings or LLMSettings()
    return {
        _actor_key(prefix, "id"): actor.actor_id,
        _actor_key(prefix, "name"): actor.character_name,
        _actor_key(prefix, "based_on"): actor.based_on_character,
        _actor_key(prefix, "corpus"): actor.source_corpus_id,
        _actor_key(prefix, "provider"): settings.provider or "openrouter",
        _actor_key(prefix, "model"): settings.model or "",
        _actor_key(prefix, "temperature"): _optional_number_text(settings.temperature),
        _actor_key(prefix, "max_tokens"): _optional_number_text(settings.max_tokens),
        _actor_key(prefix, "prompt_path"): (
            str(settings.prompt_path) if settings.prompt_path is not None else ""
        ),
        _actor_key(prefix, "reasoning"): _json_text(settings.reasoning),
    }


def _actor_key(prefix: str, field: str) -> str:
    return {
        ("1", "id"): ACTOR_1_ID_KEY,
        ("1", "name"): ACTOR_1_NAME_KEY,
        ("1", "based_on"): ACTOR_1_BASED_ON_KEY,
        ("1", "corpus"): ACTOR_1_CORPUS_KEY,
        ("1", "provider"): ACTOR_1_PROVIDER_KEY,
        ("1", "model"): ACTOR_1_MODEL_KEY,
        ("1", "temperature"): ACTOR_1_TEMPERATURE_KEY,
        ("1", "max_tokens"): ACTOR_1_MAX_TOKENS_KEY,
        ("1", "prompt_path"): ACTOR_1_PROMPT_PATH_KEY,
        ("1", "reasoning"): ACTOR_1_REASONING_KEY,
        ("2", "id"): ACTOR_2_ID_KEY,
        ("2", "name"): ACTOR_2_NAME_KEY,
        ("2", "based_on"): ACTOR_2_BASED_ON_KEY,
        ("2", "corpus"): ACTOR_2_CORPUS_KEY,
        ("2", "provider"): ACTOR_2_PROVIDER_KEY,
        ("2", "model"): ACTOR_2_MODEL_KEY,
        ("2", "temperature"): ACTOR_2_TEMPERATURE_KEY,
        ("2", "max_tokens"): ACTOR_2_MAX_TOKENS_KEY,
        ("2", "prompt_path"): ACTOR_2_PROMPT_PATH_KEY,
        ("2", "reasoning"): ACTOR_2_REASONING_KEY,
    }[(prefix, field)]


def collect_editable_config(
    session_state: dict[str, Any],
) -> tuple[EditableSessionConfig | None, list[str]]:
    errors: list[str] = []
    constraints = _parse_json_list(
        session_state,
        SCENE_CONSTRAINTS_KEY,
        "Scene constraints",
        errors,
    )
    actor_1 = _collect_actor(session_state, "1", errors)
    actor_2 = _collect_actor(session_state, "2", errors)
    director = _collect_director(session_state, errors)
    rehearsal_top_k = _optional_int(
        session_state.get(REHEARSAL_TOP_K_KEY),
        "Rehearsal top k",
        errors,
    )
    rehearsal_evidence_category_count = _optional_int(
        session_state.get(REHEARSAL_EVIDENCE_CATEGORY_COUNT_KEY),
        "Rehearsal evidence category count",
        errors,
    )

    if errors:
        return None, errors

    config = EditableSessionConfig(
        session_id=str(session_state.get(SESSION_ID_KEY, "")),
        scene=Scene(
            scene_id=str(session_state.get(SCENE_ID_KEY, "")),
            description=str(session_state.get(SCENE_DESCRIPTION_KEY, "")),
            stage_description=_optional_text(
                session_state.get(SCENE_STAGE_DESCRIPTION_KEY)
            ),
            surroundings=_optional_text(session_state.get(SCENE_SURROUNDINGS_KEY)),
            premise=_optional_text(session_state.get(SCENE_PREMISE_KEY)),
            initial_conversation_item=_optional_text(
                session_state.get(SCENE_INITIAL_ITEM_KEY)
            ),
            constraints=constraints,
        ),
        actors=[actor_1, actor_2],
        director=director,
        default_max_turns=int(session_state.get(MAX_TURNS_KEY, 0)),
        rehearsal_top_k=rehearsal_top_k,
        rehearsal_evidence_category_count=rehearsal_evidence_category_count,
    )
    validation_errors = validate_editable_config(config)
    return (None, validation_errors) if validation_errors else (config, [])


def _collect_actor(
    session_state: dict[str, Any],
    prefix: str,
    errors: list[str],
) -> ActorConfig:
    reasoning = _parse_json_object_or_null(
        session_state,
        _actor_key(prefix, "reasoning"),
        f"Actor {prefix} reasoning",
        errors,
    )
    return ActorConfig(
        actor_id=str(session_state.get(_actor_key(prefix, "id"), "")),
        character_name=str(session_state.get(_actor_key(prefix, "name"), "")),
        based_on_character=str(session_state.get(_actor_key(prefix, "based_on"), "")),
        source_corpus_id=str(session_state.get(_actor_key(prefix, "corpus"), "")),
        llm_settings=LLMSettings(
            provider=_optional_provider(
                session_state.get(_actor_key(prefix, "provider"))
            ),
            model=str(session_state.get(_actor_key(prefix, "model"), "")),
            temperature=_optional_float(
                session_state.get(_actor_key(prefix, "temperature")),
                f"Actor {prefix} temperature",
                errors,
            ),
            max_tokens=_optional_int(
                session_state.get(_actor_key(prefix, "max_tokens")),
                f"Actor {prefix} max tokens",
                errors,
            ),
            prompt_path=_optional_path(
                session_state.get(_actor_key(prefix, "prompt_path"))
            ),
            reasoning=reasoning,
        ),
    )


def _collect_director(
    session_state: dict[str, Any],
    errors: list[str],
) -> DirectorConfig | None:
    if not bool(session_state.get(DIRECTOR_ENABLED_KEY, False)):
        return None
    return DirectorConfig(
        director_id=str(session_state.get(DIRECTOR_ID_KEY, "")),
        model_name=_optional_text(session_state.get(DIRECTOR_MODEL_KEY)),
        temperature=_optional_float(
            session_state.get(DIRECTOR_TEMPERATURE_KEY),
            "Director temperature",
            errors,
        ),
    )


def start_session(session_state: dict[str, Any], settings: Settings) -> None:
    config, errors = collect_editable_config(session_state)
    if errors or config is None:
        session_state[RUNTIME_ERROR_KEY] = " ".join(errors)
        return

    log_config_ready(settings)
    loaded_session = current_loaded_session(session_state)
    session = (
        resume_core_session(loaded_session, config)
        if loaded_session is not None
        else build_core_session(config, settings)
    )
    service = SessionService(settings=settings)
    session_state[SESSION_KEY] = session
    session_state[SERVICE_KEY] = service
    session_state[CHAT_KEY] = []
    session_state[LIVE_DIALOGUE_KEY] = []
    session_state[PENDING_DIRECTOR_KEY] = ""
    session_state[LOCKED_KEY] = True
    try:
        session_state[AGENT_KEY] = ProducerAgent(
            session=session,
            session_service=service,
            settings=settings,
        )
    except Exception as exc:
        session_state[AGENT_KEY] = None
        session_state[RUNTIME_ERROR_KEY] = str(exc)
    else:
        session_state[RUNTIME_ERROR_KEY] = ""


def current_session(session_state: dict[str, Any]) -> CoreSession | None:
    value = session_state.get(SESSION_KEY)
    return value if isinstance(value, CoreSession) else None


def current_loaded_session(session_state: dict[str, Any]) -> CoreSession | None:
    value = session_state.get(LOADED_SESSION_KEY)
    return value if isinstance(value, CoreSession) else None


def current_agent(session_state: dict[str, Any]) -> ProducerAgent | None:
    value = session_state.get(AGENT_KEY)
    return value if isinstance(value, ProducerAgent) else None


def live_dialogue(session_state: dict[str, Any]) -> list[RecentDialogueEntry]:
    value = session_state.get(LIVE_DIALOGUE_KEY)
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, RecentDialogueEntry)]


def append_chat_message(session_state: dict[str, Any], message: dict[str, Any]) -> None:
    chat = session_state.setdefault(CHAT_KEY, [])
    if isinstance(chat, list):
        chat.append(message)


def remove_chat_message(session_state: dict[str, Any], message_id: str) -> None:
    chat = session_state.get(CHAT_KEY)
    if not isinstance(chat, list):
        return
    session_state[CHAT_KEY] = [
        message
        for message in chat
        if not (isinstance(message, dict) and message.get("id") == message_id)
    ]


def _parse_json_list(
    session_state: dict[str, Any],
    key: str,
    field_name: str,
    errors: list[str],
) -> list[str]:
    raw_value = str(session_state.get(key, "[]") or "[]")
    try:
        value = json.loads(raw_value)
        return ensure_json_string_list(field_name, value)
    except json.JSONDecodeError as exc:
        errors.append(json_error(field_name, exc.msg))
    except ValueError as exc:
        errors.append(str(exc))
    return []


def _parse_json_object_or_null(
    session_state: dict[str, Any],
    key: str,
    field_name: str,
    errors: list[str],
) -> dict[str, Any] | None:
    raw_value = str(session_state.get(key, "null") or "null")
    try:
        value = json.loads(raw_value)
        return ensure_json_object_or_null(field_name, value)
    except json.JSONDecodeError as exc:
        errors.append(json_error(field_name, exc.msg))
    except ValueError as exc:
        errors.append(str(exc))
    return None


def _optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _optional_path(value: Any) -> Path | None:
    text = str(value or "").strip()
    return Path(text) if text else None


def _optional_float(value: Any, field_name: str, errors: list[str]) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        errors.append(f"{field_name} must be a number.")
        return None


def _optional_int(value: Any, field_name: str, errors: list[str]) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        errors.append(f"{field_name} must be an integer.")
        return None


def _optional_number_text(value: int | float | None) -> str:
    return "" if value is None else str(value)


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True)


def model_options_with_current(current: str) -> list[str]:
    options = list(MODEL_OPTIONS)
    if current and current not in options:
        return [current, *options]
    return options


def provider_options_with_current(current: str) -> list[str]:
    options = list(PROVIDER_OPTIONS)
    if current and current not in options:
        return [current, *options]
    return options


def _optional_provider(value: Any) -> LLMProvider | None:
    text = _optional_text(value)
    if text is None:
        return None
    if text in PROVIDER_OPTIONS:
        return cast(LLMProvider, text)
    return LLMSettings.model_validate({"provider": text}).provider
