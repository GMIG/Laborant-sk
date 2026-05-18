from __future__ import annotations

from typing import Any

from storylab.rag_lab.config import Settings
from storylab.rag_lab.corpus_registry import CorpusInfo
from storylab.rag_lab.models import CoreSession, RecentDialogueEntry
from storylab.rag_lab.producer_agent import ProducerAgent
from storylab.rag_lab.session_service import SessionService

from char_lab_streamlit.constants import MODEL_OPTIONS
from char_lab_streamlit.session_builder import ActorSetup, CharLabSetup, build_core_session


LOCKED_KEY = "char_lab_setup_locked"
SESSION_KEY = "char_lab_session"
SERVICE_KEY = "char_lab_session_service"
AGENT_KEY = "char_lab_producer_agent"
CHAT_KEY = "char_lab_chat"
LIVE_DIALOGUE_KEY = "char_lab_live_dialogue"
RUNTIME_ERROR_KEY = "char_lab_runtime_error"
PENDING_DIRECTOR_KEY = "char_lab_pending_director_instruction"

ACTOR_1_NAME_KEY = "char_lab_actor_1_name"
ACTOR_1_BASED_ON_KEY = "char_lab_actor_1_based_on"
ACTOR_1_CORPUS_KEY = "char_lab_actor_1_corpus"
ACTOR_1_MODEL_KEY = "char_lab_actor_1_model"
ACTOR_2_NAME_KEY = "char_lab_actor_2_name"
ACTOR_2_BASED_ON_KEY = "char_lab_actor_2_based_on"
ACTOR_2_CORPUS_KEY = "char_lab_actor_2_corpus"
ACTOR_2_MODEL_KEY = "char_lab_actor_2_model"
SCENE_DESCRIPTION_KEY = "char_lab_scene_description"
MAX_TURNS_KEY = "char_lab_max_turns"


def initialize_state(
    session_state: dict[str, Any],
    settings: Settings,
    corpus_infos: list[CorpusInfo],
) -> None:
    session_state.setdefault(LOCKED_KEY, True)
    session_state.setdefault(CHAT_KEY, [])
    session_state.setdefault(LIVE_DIALOGUE_KEY, [])
    session_state.setdefault(RUNTIME_ERROR_KEY, "")
    session_state.setdefault(PENDING_DIRECTOR_KEY, "")
    _initialize_setup_values(session_state, settings, corpus_infos)
    if SESSION_KEY not in session_state and corpus_infos:
        reset_runtime(session_state, settings)


def _initialize_setup_values(
    session_state: dict[str, Any],
    settings: Settings,
    corpus_infos: list[CorpusInfo],
) -> None:
    corpus_ids = [info.corpus_id for info in corpus_infos]
    first_corpus = corpus_ids[0] if corpus_ids else ""
    second_corpus = corpus_ids[1] if len(corpus_ids) > 1 else first_corpus
    default_model = _default_model(settings)

    session_state.setdefault(ACTOR_1_NAME_KEY, "Fekla")
    session_state.setdefault(ACTOR_1_BASED_ON_KEY, "Olenka")
    session_state.setdefault(ACTOR_1_CORPUS_KEY, first_corpus)
    session_state.setdefault(ACTOR_1_MODEL_KEY, default_model)
    session_state.setdefault(ACTOR_2_NAME_KEY, "Papa Molo")
    session_state.setdefault(ACTOR_2_BASED_ON_KEY, "Sherlock Holmes")
    session_state.setdefault(ACTOR_2_CORPUS_KEY, second_corpus)
    session_state.setdefault(ACTOR_2_MODEL_KEY, default_model)
    session_state.setdefault(
        SCENE_DESCRIPTION_KEY,
        (
            "Two people must clear out someone else's room after the owner's "
            "death. One wants to preserve the belongings. The other must empty "
            "the room by evening."
        ),
    )
    session_state.setdefault(MAX_TURNS_KEY, 6)


def _default_model(settings: Settings) -> str:
    if settings.actor_turn.model in MODEL_OPTIONS:
        return str(settings.actor_turn.model)
    return MODEL_OPTIONS[0]


def collect_setup(session_state: dict[str, Any]) -> CharLabSetup:
    return CharLabSetup(
        actor_1=ActorSetup(
            character_name=str(session_state.get(ACTOR_1_NAME_KEY, "")),
            based_on_character=str(session_state.get(ACTOR_1_BASED_ON_KEY, "")),
            source_corpus_id=str(session_state.get(ACTOR_1_CORPUS_KEY, "")),
            model=str(session_state.get(ACTOR_1_MODEL_KEY, "")),
        ),
        actor_2=ActorSetup(
            character_name=str(session_state.get(ACTOR_2_NAME_KEY, "")),
            based_on_character=str(session_state.get(ACTOR_2_BASED_ON_KEY, "")),
            source_corpus_id=str(session_state.get(ACTOR_2_CORPUS_KEY, "")),
            model=str(session_state.get(ACTOR_2_MODEL_KEY, "")),
        ),
        scene_description=str(session_state.get(SCENE_DESCRIPTION_KEY, "")),
        max_turns=int(session_state.get(MAX_TURNS_KEY, 0)),
    )


def reset_runtime(session_state: dict[str, Any], settings: Settings) -> None:
    session = build_core_session(collect_setup(session_state), settings)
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
        if not (
            isinstance(message, dict)
            and message.get("id") == message_id
        )
    ]
