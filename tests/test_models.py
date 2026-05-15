from __future__ import annotations

from storylab.rag_lab.models import ActorTurn, RecentDialogueEntry


def test_actor_turn_serialization_excludes_proposed_conversation_item():
    turn = ActorTurn(
        raw_reply="ACTION: [none]\nLINE: [silence]",
        action="[none]",
        line="[silence]",
    )

    assert "proposed_conversation_item" not in turn.model_dump(mode="json")


def test_recent_dialogue_entry_serialization_excludes_proposed_conversation_item():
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

    assert "proposed_conversation_item" not in entry.model_dump(mode="json")
