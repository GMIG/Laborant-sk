from __future__ import annotations

import json

from char_lab.models import (
    ActorConfig,
    ActorTurn,
    CoreSession,
    RecentDialogueEntry,
    Scene,
    TakeResult,
)
from char_lab_session_viewer.components import (
    dialogue_html,
    json_display_text,
    session_status_items,
)


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="take_completed",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            )
        ],
        rehearsal_results=[],
        latest_take_result=TakeResult(
            scene_id="scene-a",
            max_turns=1,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id="actor-a",
                    character_name="Fekla",
                    turn=ActorTurn(
                        raw_reply="Raw",
                        action="looks away",
                        line="Line.",
                    ),
                )
            ],
        ),
    )


def test_session_status_items_counts_runtime_state() -> None:
    items = session_status_items(_session(), settings_status="settings applied")

    assert items == {
        "session_id": "session-a",
        "status": "take_completed",
        "actor_count": "1",
        "rehearsal_result_count": "0",
        "latest_take_turn_count": "1",
        "settings": "settings applied",
    }


def test_dialogue_html_renders_latest_take_only() -> None:
    html = dialogue_html(_session())

    assert 'class="session-viewer-dialogue"' in html
    assert "#1" in html
    assert "Fekla" in html
    assert "looks away" in html
    assert "Line." in html


def test_dialogue_html_empty_state() -> None:
    session = _session()
    session.latest_take_result = None

    assert "No take result." in dialogue_html(session)


def test_json_display_text_is_pretty_json() -> None:
    text = json_display_text({"b": 2, "a": 1})

    assert json.loads(text) == {"a": 1, "b": 2}
    assert text.endswith("\n")
