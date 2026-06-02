from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from char_lab_streamlit import state
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    CoreSession,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    SourceReference,
    TakeResult,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        runs_dir=tmp_path / "runs",
        actor_turn=LLMSettings(
            model="openai/gpt-4.1-mini",
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("prompts/take_actor_prompt.md"),
        ),
        rehearsal_retrieval_top_k=3,
    )


def _session() -> CoreSession:
    return CoreSession(
        session_id="saved-session",
        status="draft",
        scene=Scene(
            scene_id="saved-scene",
            description="Saved scene.",
            constraints=["Keep it short"],
        ),
        actors=[
            ActorConfig(
                actor_id="actor_1",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
                llm_settings=LLMSettings(
                    model="openai/gpt-4o-mini",
                    temperature=0.3,
                    max_tokens=500,
                    prompt_path=Path("prompts/take_actor_prompt.md"),
                    reasoning={"effort": "low"},
                ),
            ),
            ActorConfig(
                actor_id="actor_2",
                character_name="Papa Molo",
                based_on_character="Holmes",
                source_corpus_id="doyle",
                llm_settings=LLMSettings(
                    provider="ollama",
                    model="llama3.1",
                    temperature=0.4,
                    max_tokens=600,
                ),
            ),
        ],
        default_max_turns=7,
        rehearsal_top_k=4,
        rehearsal_evidence_category_count=2,
        rehearsal_results=[
            ActorRehearsalResult(
                actor_id="actor_1",
                source_corpus_id="chekhov",
                status="legacy_instruction_only",
                post_read_instruction=ActorRehearsalInstruction(
                    instruction_id="instruction_fekla",
                    instruction="Use pressure.",
                    supporting_sources=[
                        SourceReference(
                            actor_id="actor_1",
                            corpus_id="chekhov",
                            chunk_id="chunk_1",
                        )
                    ],
                    created_at="2026-05-18T10:00:00Z",
                ),
            ),
            ActorRehearsalResult(
                actor_id="actor_2",
                source_corpus_id="doyle",
                status="legacy_instruction_only",
                post_read_instruction=ActorRehearsalInstruction(
                    instruction_id="instruction_papa",
                    instruction="Stay practical.",
                    supporting_sources=[
                        SourceReference(
                            actor_id="actor_2",
                            corpus_id="doyle",
                            chunk_id="chunk_2",
                        )
                    ],
                    created_at="2026-05-18T10:00:00Z",
                ),
            ),
        ],
        latest_director_instruction="Loaded instruction.",
        latest_take_result=TakeResult(
            scene_id="saved-scene",
            max_turns=1,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id="actor_1",
                    character_name="Fekla",
                    turn=ActorTurn(raw_reply="Raw", action="", line="Line."),
                )
            ],
        ),
        created_at="2026-05-18T10:00:00Z",
    )


def _write_session(path: Path, session: CoreSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(session.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )


def test_initialize_state_populates_defaults_without_runtime_session(
    tmp_path: Path,
) -> None:
    session_state: dict[str, Any] = {}

    state.initialize_state(session_state, _settings(tmp_path), [])

    assert session_state[state.LOCKED_KEY] is False
    assert state.SESSION_KEY not in session_state
    assert state.AGENT_KEY not in session_state
    assert session_state[state.SESSION_ID_KEY] == "char-lab-runtime-session"


def test_saved_session_paths_lists_json_newest_first(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    sessions_dir = settings.runs_dir / "sessions"
    older = sessions_dir / "older.json"
    newer = sessions_dir / "newer.json"
    ignored = sessions_dir / "ignored.txt"
    _write_session(older, _session())
    _write_session(newer, _session())
    ignored.write_text("ignore", encoding="utf-8")
    older.touch()
    newer.touch()

    paths = state.saved_session_paths(settings)

    assert paths == [newer, older]


def test_load_session_file_populates_form_without_creating_agent(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    _write_session(session_path, _session())
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])

    state.load_session_file_into_form(session_state, settings, session_path)

    assert session_state[state.SESSION_ID_KEY] == "saved-session"
    assert session_state[state.SCENE_ID_KEY] == "saved-scene"
    assert session_state[state.SCENE_DESCRIPTION_KEY] == "Saved scene."
    assert session_state[state.SCENE_CONSTRAINTS_KEY] == '[\n  "Keep it short"\n]'
    assert session_state[state.ACTOR_1_MODEL_KEY] == "openai/gpt-4o-mini"
    assert session_state[state.ACTOR_1_PROVIDER_KEY] == "openrouter"
    assert session_state[state.ACTOR_2_PROVIDER_KEY] == "ollama"
    assert session_state[state.ACTOR_1_REASONING_KEY] == '{\n  "effort": "low"\n}'
    assert session_state[state.MAX_TURNS_KEY] == 7
    assert session_state[state.REHEARSAL_EVIDENCE_CATEGORY_COUNT_KEY] == "2"
    assert state.SESSION_KEY not in session_state
    assert state.AGENT_KEY not in session_state
    assert state.current_loaded_session(session_state) is not None
    assert (
        session_state[state.LOADED_SESSION_SUMMARY_KEY]["latest_take_turn_count"] == "1"
    )


def test_collect_editable_config_reports_invalid_json(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, _settings(tmp_path), [])
    session_state[state.SCENE_CONSTRAINTS_KEY] = "{bad json"

    config, errors = state.collect_editable_config(session_state)

    assert config is None
    assert errors == [
        "Scene constraints must be valid JSON: Expecting property name enclosed in double quotes"
    ]


def test_start_session_with_loaded_ready_preserves_results_and_status(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "ready"
    saved_session.latest_take_result = None
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {
        state.CHAT_KEY: [{"kind": "user", "content": "old"}],
        state.LIVE_DIALOGUE_KEY: ["old"],
        state.PENDING_DIRECTOR_KEY: "old",
    }
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)

    state.start_session(session_state, settings)

    runtime_session = state.current_session(session_state)
    assert runtime_session is not None
    assert runtime_session.status == "ready"
    assert runtime_session.session_id == "saved-session"
    assert len(runtime_session.rehearsal_results) == 2
    assert runtime_session.latest_take_result is None
    assert runtime_session.latest_director_instruction == "Loaded instruction."
    assert session_state[state.CHAT_KEY] == []
    assert session_state[state.LIVE_DIALOGUE_KEY] == []
    assert session_state[state.PENDING_DIRECTOR_KEY] == ""
    assert session_state[state.LOCKED_KEY] is True
    assert state.current_agent(session_state) is not None


def test_start_session_logs_safe_configuration_once(tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "ready"
    saved_session.latest_take_result = None
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.runtime_logging"):
        state.start_session(session_state, settings)

    assert caplog.text.count("config.ready") == 1
    assert "openrouter_key_present=False" in caplog.text


def test_start_session_with_loaded_take_completed_preserves_latest_take(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "take_completed"
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)

    state.start_session(session_state, settings)

    runtime_session = state.current_session(session_state)
    assert runtime_session is not None
    assert runtime_session.status == "take_completed"
    assert runtime_session.latest_take_result == saved_session.latest_take_result


def test_start_session_with_loaded_session_patches_sidebar_edits(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "ready"
    saved_session.latest_take_result = None
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)
    session_state[state.SESSION_ID_KEY] = "patched-session"
    session_state[state.SCENE_DESCRIPTION_KEY] = "Patched scene."
    session_state[state.ACTOR_1_NAME_KEY] = "Patched Fekla"
    session_state[state.MAX_TURNS_KEY] = 11

    state.start_session(session_state, settings)

    runtime_session = state.current_session(session_state)
    assert runtime_session is not None
    assert runtime_session.session_id == "patched-session"
    assert runtime_session.scene.description == "Patched scene."
    assert runtime_session.actors[0].character_name == "Patched Fekla"
    assert runtime_session.actors[1].llm_settings is not None
    assert runtime_session.actors[1].llm_settings.provider == "ollama"
    assert runtime_session.default_max_turns == 11
    assert runtime_session.status == "ready"
    assert runtime_session.rehearsal_results == saved_session.rehearsal_results


def test_clearing_loaded_session_returns_start_to_fresh_draft(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    session_path = settings.runs_dir / "sessions" / "saved.json"
    saved_session = _session()
    saved_session.status = "ready"
    saved_session.latest_take_result = None
    _write_session(session_path, saved_session)
    session_state: dict[str, Any] = {}
    state.initialize_state(session_state, settings, [])
    state.load_session_file_into_form(session_state, settings, session_path)

    state.clear_loaded_session(session_state)
    state.start_session(session_state, settings)

    runtime_session = state.current_session(session_state)
    assert runtime_session is not None
    assert runtime_session.status == "draft"
    assert runtime_session.rehearsal_results == []
    assert runtime_session.latest_director_instruction == ""
    assert state.current_loaded_session(session_state) is None
    assert session_state[state.LOADED_SESSION_PATH_KEY] == ""
    assert session_state[state.LOADED_SESSION_SUMMARY_KEY] == {}
    assert session_state[state.CHAT_KEY] == []
    assert session_state[state.LIVE_DIALOGUE_KEY] == []
    assert session_state[state.PENDING_DIRECTOR_KEY] == ""
    assert session_state[state.LOCKED_KEY] is True
    assert state.current_agent(session_state) is not None
