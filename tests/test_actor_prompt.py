from __future__ import annotations

from storylab.rag_lab.actor_prompt import build_actor_prompt
from storylab.rag_lab.models import ActorPromptInput, RetrievedChunk


def test_actor_prompt_labels_source_fragments_and_rehearsal_instruction():
    fragments = [
        RetrievedChunk(
            corpus_id="c1",
            chunk_id="chunk_00001",
            text="A labelled source fragment.",
            metadata={"corpus_id": "c1"},
        )
    ]
    prompt = build_actor_prompt(
        ActorPromptInput(
            actor_name="Anna",
            scene_setup="A drawing room.",
            director_instruction="Answer with restraint.",
            recent_dialogue="Vronsky asks a question.",
            source_fragments=fragments,
        )
    )

    assert "SOURCE FRAGMENTS" in prompt
    assert "OUTPUT RULES" in prompt
    assert "[corpus_id=c1 chunk_id=chunk_00001]" in prompt
    assert "Write only the active actor's next turn." in prompt
