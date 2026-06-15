from __future__ import annotations


MODEL_OPTIONS: tuple[str, ...] = (
    "openai/gpt-5-nano",
    "openai/gpt-4.1-nano",
    "openai/gpt-4.1-mini",
    "openai/gpt-4o-mini",
    "openai/gpt-5.4-nano",
    "openai/gpt-5-mini",
    "openai/gpt-3.5-turbo",
    "openai/gpt-5.4-mini",
    "openai/gpt-5.2",
    "openai/gpt-5.2-codex",
    "openai/gpt-5.4",
    "anthropic/claude-3-haiku",
    "anthropic/claude-3.5-haiku",
    "anthropic/claude-haiku-4.5",
    "llama3.1",
    "llama3.1:8b",
    "llama3:8b",
    "mistral:7b",
    "qwen2.5:7b",
    "qwen3:8b",
    "qwen2.5-coder:7b",
    "gemma:7b",
    "gemma2:9b",
    "neural-chat:7b",
)

PROVIDER_OPTIONS: tuple[str, ...] = ("openrouter", "ollama")

ACTOR_1_ID = "actor_1"
ACTOR_2_ID = "actor_2"
SESSION_ID = "char-lab-runtime-session"
SCENE_ID = "char-lab-scene"
