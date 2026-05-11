from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr

from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import ActorPromptInput

OUTPUT_RULES = [
    "Write only the active actor's next turn.",
    "Do not write the other actor.",
    "Do not summarize the source.",
    "Do not explain the corpus.",
    "Do not quote long passages from the source.",
    "Use the rehearsal instructions as pressure, not as text to copy.",
]


def build_actor_prompt(prompt_input: ActorPromptInput) -> str:
    fragments = "\n\n".join(
        (
            f"[corpus_id={fragment.corpus_id} chunk_id={fragment.chunk_id}]\n"
            f"{fragment.text.strip()}"
        )
        for fragment in prompt_input.source_fragments
    )
    recent_dialogue = prompt_input.recent_dialogue or "None."
    rules = "\n".join(f"- {rule}" for rule in OUTPUT_RULES)

    return (
        f"ACTIVE ACTOR\n{prompt_input.actor_name}\n\n"
        f"SCENE SETUP\n{prompt_input.scene_setup}\n\n"
        f"DIRECTOR INSTRUCTION\n{prompt_input.director_instruction}\n\n"
        f"RECENT DIALOGUE\n{recent_dialogue}\n\n"
        "SOURCE FRAGMENTS (retrieved; use for grounding, do not copy)\n"
        f"{fragments or 'No source fragments retrieved.'}\n\n"
        "OUTPUT RULES\n"
        f"{rules}\n\n"
        f"Write {prompt_input.actor_name}'s next turn only."
    )


def generate_actor_response(
    prompt_input: ActorPromptInput,
    settings: Settings | None = None,
) -> tuple[str, str]:
    settings = settings or load_settings()
    prompt = build_actor_prompt(prompt_input)
    model = settings.chat_model
    api_key = settings.openrouter_api_key
    if not model or not api_key:
        raise RuntimeError("actor response model unavailable")

    from langchain_openai import ChatOpenAI

    chat = ChatOpenAI(
        model=model,
        api_key=SecretStr(api_key),
        base_url=settings.openrouter_base_url,
        temperature=settings.temperature,
        max_completion_tokens=settings.max_tokens,
    )
    response = chat.invoke(
        [
            SystemMessage(
                content=(
                    "You are generating one literary actor turn. "
                    "Obey the output rules exactly."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    return str(response.content).strip(), prompt
