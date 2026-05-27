from __future__ import annotations

from char_lab_streamlit.components import (
    _dialogue_body_html,
    _dialogue_entries,
    _scrollable_embed_document,
    _dialogue_status_strip_html,
    _dialogue_styles_html,
    _producer_chat_html,
    _session_info_html,
    _session_info_styles_html,
)
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    ActorTurn,
    CoreSession,
    ProducerToolEvent,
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
        rehearsal_evidence_category_count=3,
        rehearsal_results=[
            ActorRehearsalResult(
                actor_id="actor_1",
                source_corpus_id="chekhov",
                status="legacy_instruction_only",
                post_read_instruction=ActorRehearsalInstruction(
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
                ),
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


def test_dialogue_status_strip_includes_session_context_and_max_turns() -> None:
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
    assert "Max turns" in html
    assert ">8<" in html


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
    assert "height: 460px;" in css
    assert "box-sizing: border-box;" in css
    assert "overflow-y: scroll;" in css
    assert "scrollbar-gutter: stable;" in css


def test_producer_chat_html_is_fixed_width_and_scrollable() -> None:
    html = _producer_chat_html(
        [
            {"kind": "user", "content": "run take"},
            {"kind": "thinking", "content": "Thinking..."},
        ]
    )
    css = _dialogue_styles_html()

    assert 'class="char-producer-window"' in html
    assert 'class="char-producer-message user"' in html
    assert 'class="char-producer-message thinking"' in html
    assert "run take" in html
    assert "Thinking..." in html
    assert ".char-producer-window" in css
    assert "width: 100%;" in css
    assert "height: 360px;" in css
    assert "background: #161b22;" in css
    assert "overflow-y: scroll;" in css
    assert "scrollbar-gutter: stable;" in css


def test_producer_chat_html_renders_tool_events() -> None:
    html = _producer_chat_html(
        [
            {
                "kind": "event",
                "event": ProducerToolEvent(
                    phase="started",
                    tool_name="run_take",
                    message="Starting take.",
                ),
            }
        ]
    )

    assert 'class="producer-event started"' in html
    assert "run_take" in html
    assert "Starting take." in html


def test_scrollable_embed_document_scrolls_to_bottom() -> None:
    html = _scrollable_embed_document(
        '<div class="char-producer-window">content</div>',
        scroll_selector=".char-producer-window",
    )

    assert "requestAnimationFrame" in html
    assert 'document.querySelector(scrollSelector)' in html
    assert 'const scrollSelector = ".char-producer-window";' in html
    assert "scrollTarget.scrollTop = scrollTarget.scrollHeight;" in html


def test_session_info_includes_status_and_rehearsal_summary() -> None:
    session = _session()
    html = _session_info_html(session, "Active runtime")

    assert "Active runtime" in html
    assert "Status" in html
    assert "draft" in html
    assert "Rehearsal results" in html
    assert ">1<" in html
    assert "Latest take turns" in html
    assert "Fekla" in html
    assert "instruction_fekla" in html
    assert "legacy_instruction_only" in html
    assert "chekhov:chunk_1" in html
    assert "Papa Molo" in html
    assert "No rehearsal result." in html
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


def test_session_info_assigns_results_by_explicit_actor_id() -> None:
    session = _session()
    session.rehearsal_results = [
        ActorRehearsalResult(
            actor_id="actor_1",
            source_corpus_id="chekhov",
            status="legacy_instruction_only",
            post_read_instruction=ActorRehearsalInstruction(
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
        ),
        ActorRehearsalResult(
            actor_id="actor_2",
            source_corpus_id="doyle",
            status="legacy_instruction_only",
            post_read_instruction=ActorRehearsalInstruction(
                instruction_id="instruction_papa",
                instruction="Stay practical and preserve what matters.",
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
    ]

    html = _session_info_html(session, "Loaded source")

    assert (
        'Fekla</div><div class="char-session-muted">instruction_fekla | '
        "legacy_instruction_only</div>"
        in html
    )
    assert (
        'Papa Molo</div><div class="char-session-muted">instruction_papa | '
        "legacy_instruction_only</div>"
        in html
    )
    assert "chekhov:chunk_1" in html
    assert "doyle:chunk_2" in html
    assert "No rehearsal result." not in html


def test_session_info_styles_define_panel_contrast() -> None:
    css = _session_info_styles_html()

    assert ".char-session-panel" in css
    assert "color: #24292f;" in css
    assert ".char-session-grid" in css
