from __future__ import annotations

from storylab.rag_lab.models import ActorTurn, RecentDialogueEntry, TakeState


def test_actor_turn_defaults_proposed_conversation_item_to_empty_string():
    turn = ActorTurn(
        raw_reply="ACTION: [none]\nLINE: [silence]",
        action="[none]",
        line="[silence]",
    )

    assert turn.proposed_conversation_item == ""
    assert turn.model_dump(mode="json")["proposed_conversation_item"] == ""


def test_recent_dialogue_entry_defaults_proposed_conversation_item_to_empty_string():
    entry = RecentDialogueEntry(
        dialogue_number=1,
        actor_id="actor-fekla",
        character_name="Fekla",
        turn=ActorTurn(
            raw_reply="ACTION: [none]\nLINE: [silence]",
            action="[none]",
            line="[silence]",
        ),
    )

    assert entry.proposed_conversation_item == ""
    assert entry.model_dump(mode="json")["proposed_conversation_item"] == ""


def test_take_state_tracks_latest_proposed_conversation_item():
    state = TakeState()

    assert state.latest_proposed_conversation_item == ""
    assert state.model_dump(mode="json") == {
        "latest_proposed_conversation_item": ""
    }
