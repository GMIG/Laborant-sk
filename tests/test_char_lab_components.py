from __future__ import annotations

from char_lab_streamlit.components import (
    _dialogue_body_html,
    _dialogue_entries,
    _dialogue_status_strip_html,
    _dialogue_styles_html,
    _session_info_html,
    _session_info_styles_html,
)
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    CoreSession,
    RecentDialogueEntry,
    Scene,
    SourceReference,
    TakeResult,
)


def _session() -> CoreSession:
    return CoreSession(
        session_id="session",
        scene=Scene(scene_id="scene", description="A room must be cleared."),
        actors=[
            ActorConfig(
                actor_id="actor_1",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            ),
            ActorConfig(
                actor_id="actor_2",
                character_name="Papa Molo",
                based_on_character="Holmes",
                source_corpus_id="doyle",
            ),
        ],
        default_max_turns=6,
        rehearsal_top_k=3,
        rehearsal_instructions=[
            ActorRehearsalInstruction(
                instruction_id="instruction_fekla",
                instruction=(
                    "Use the pressure of practical work while resisting "
                    "sentimental explanation."
                ),
                supporting_sources=[
                    SourceReference(
                        actor_id="actor_1",
                        corpus_id="chekhov",
                        chunk_id="chunk_1",
                    )
                ],
                created_at="2026-05-18T10:00:00Z",
            )
        ],
        latest_director_instruction="Preserve the pressure.",
        created_at="2026-05-18T10:00:00Z",
    )


def _entry(
    dialogue_number: int,
    actor_id: str,
    character_name: str,
    *,
    action: str = "",
    line: str = "Line text.",
) -> RecentDialogueEntry:
    return RecentDialogueEntry(
        dialogue_number=dialogue_number,
        actor_id=actor_id,
        character_name=character_name,
        turn=ActorTurn(raw_reply=line, action=action, line=line),
    )


def test_dialogue_status_strip_includes_session_context_and_last_take_turns() -> None:
    html = _dialogue_status_strip_html(
        _session(),
        director_instruction="Keep it terse.",
        max_turns=8,
    )

    assert "Created/Updated" in html
    assert "2026-05-18T10:00:00Z" in html
    assert "Director commentary" in html
    assert "Keep it terse." in html
    assert "Scene" in html
    assert "A room must be cleared." in html
    assert "Last take turns" in html
    assert "No take yet" in html


def test_dialogue_status_strip_uses_latest_take_turn_count_when_present() -> None:
    session = _session()
    session.latest_take_result = TakeResult(
        scene_id="scene",
        max_turns=4,
        recent_dialogue=[_entry(1, "actor_1", "Fekla", line="Stored.")],
    )

    html = _dialogue_status_strip_html(
        session,
        director_instruction="Keep it terse.",
        max_turns=8,
    )

    assert "Last take turns" in html
    assert ">4<" in html


def test_dialogue_body_is_scrollable_and_places_second_actor_on_right() -> None:
    html = _dialogue_body_html(
        _session(),
        [
            _entry(1, "actor_1", "Fekla", action="looks away", line="We wait."),
            _entry(2, "actor_2", "Papa Molo", line="We cannot."),
        ],
    )

    assert 'class="char-dialogue-scroll"' in html
    assert 'class="char-dialogue-row left"' in html
    assert 'class="char-dialogue-row right"' in html
    assert "#1 &middot; Fekla" in html
    assert "looks away" in html
    assert "We cannot." in html
    assert "\n    <div" not in html


def test_dialogue_body_empty_state_stays_inside_scroll_panel() -> None:
    html = _dialogue_body_html(_session(), [])

    assert 'class="char-dialogue-scroll"' in html
    assert "No take yet." in html


def test_dialogue_entries_prefers_live_entries_over_latest_take() -> None:
    session = _session()
    session.latest_take_result = TakeResult(
        scene_id="scene",
        max_turns=6,
        recent_dialogue=[_entry(1, "actor_1", "Fekla", line="Stored.")],
    )
    live_entry = _entry(2, "actor_2", "Papa Molo", line="Live.")

    assert _dialogue_entries(session, [live_entry]) == [live_entry]


def test_dialogue_styles_set_explicit_line_contrast() -> None:
    css = _dialogue_styles_html()

    assert ".char-dialogue-line" in css
    assert "color: #24292f;" in css
    assert "max-height: 460px;" in css
    assert "overflow-y: auto;" in css


def test_session_info_includes_status_and_rehearsal_summary() -> None:
    session = _session()
    html = _session_info_html(session, "Active runtime")

    assert "Active runtime" in html
    assert "Status" in html
    assert "draft" in html
    assert "Rehearsal instructions" in html
    assert ">1<" in html
    assert "Latest take turns" in html
    assert "Fekla" in html
    assert "instruction_fekla" in html
    assert "chekhov:chunk_1" in html
    assert "Papa Molo" in html
    assert "No rehearsal instruction." in html
    assert "\n                <div" not in html


def test_session_info_counts_latest_take_turns() -> None:
    session = _session()
    session.latest_take_result = TakeResult(
        scene_id="scene",
        max_turns=2,
        recent_dialogue=[
            _entry(1, "actor_1", "Fekla"),
            _entry(2, "actor_2", "Papa Molo"),
        ],
    )

    html = _session_info_html(session, "Loaded source")

    assert "Loaded source" in html
    assert "Latest take turns" in html
    assert ">2<" in html


def test_session_info_assigns_distinct_rehearsals_when_actor_ids_are_ambiguous() -> None:
    session = _session()
    session.rehearsal_instructions = [
        ActorRehearsalInstruction(
            instruction_id="instruction_fekla",
            instruction="Use pressure from practical work.",
            supporting_sources=[
                SourceReference(
                    actor_id="actor_1",
                    corpus_id="chekhov",
                    chunk_id="chunk_1",
                )
            ],
            created_at="2026-05-18T10:00:00Z",
        ),
        ActorRehearsalInstruction(
            instruction_id="instruction_papa",
            instruction="Stay practical and preserve what matters.",
            supporting_sources=[
                SourceReference(
                    actor_id="actor_1",
                    corpus_id="doyle",
                    chunk_id="chunk_2",
                )
            ],
            created_at="2026-05-18T10:00:00Z",
        ),
    ]

    html = _session_info_html(session, "Loaded source")

    assert (
        'Fekla</div><div class="char-session-muted">instruction_fekla</div>'
        in html
    )
    assert (
        'Papa Molo</div><div class="char-session-muted">instruction_papa</div>'
        in html
    )
    assert "chekhov:chunk_1" in html
    assert "doyle:chunk_2" in html
    assert "No rehearsal instruction." not in html


def test_session_info_styles_define_panel_contrast() -> None:
    css = _session_info_styles_html()

    assert ".char-session-panel" in css
    assert "color: #24292f;" in css
    assert ".char-session-grid" in css
