from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


LLMProvider = Literal["openrouter", "ollama"]


class LLMSettings(BaseModel):
    provider: LLMProvider | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_path: Path | None = None
    reasoning: dict[str, Any] | None = None


class CorpusInfo(BaseModel):
    corpus_id: str
    title: str
    author: str | None = None
    language: str = "unknown"
    source_path: str
    vector_store_path: str
    embedding_model: str
    splitter_config: dict[str, Any]
    chunk_count: int
    created_at: str
    status: str = "ready"


class ValidationResult(BaseModel):
    success: bool
    errors: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    corpus_id: str
    chunk_id: str
    text: str
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActorTurn(BaseModel):
    raw_reply: str
    action: str
    line: str


class RecentDialogueEntry(BaseModel):
    dialogue_number: int
    actor_id: str
    character_name: str
    turn: ActorTurn


class TakeResult(BaseModel):
    scene_id: str
    max_turns: int
    recent_dialogue: list[RecentDialogueEntry] = Field(default_factory=list)


class Scene(BaseModel):
    scene_id: str
    description: str = ""
    stage_description: str | None = None
    surroundings: str | None = None
    premise: str | None = None
    initial_conversation_item: str | None = None
    constraints: list[str] = Field(default_factory=list)


class ActorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_id: str
    character_name: str
    based_on_character: str
    source_corpus_id: str
    llm_settings: LLMSettings | None = None


class DirectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    director_id: str = "director"
    model_name: str | None = None
    temperature: float | None = None


class RehearsalQueryItem(BaseModel):
    selected_category: str
    why_this_category: str
    query: str


class RehearsalQuery(BaseModel):
    query_id: str
    actor_id: str
    source_corpus_id: str
    scene_id: str
    items: list[RehearsalQueryItem]
    raw_response: str | None = None
    created_at: str


class SourceReference(BaseModel):
    actor_id: str
    corpus_id: str
    chunk_id: str


class ActorRehearsalInstruction(BaseModel):
    instruction_id: str
    instruction: str
    supporting_sources: list[SourceReference]
    created_at: str
    raw_response: str | None = None


SessionStatus = Literal["draft", "ready", "take_completed"]


class CoreSession(BaseModel):
    session_id: str
    status: SessionStatus = "draft"

    scene: Scene
    actors: list[ActorConfig]
    director: DirectorConfig | None = None

    default_max_turns: int | None = None
    rehearsal_top_k: int | None = None

    rehearsal_instructions: list[ActorRehearsalInstruction] = Field(
        default_factory=list
    )
    rehearsal_save_paths: list[str] = Field(default_factory=list)

    latest_director_instruction: str = ""
    latest_take_result: TakeResult | None = None

    created_at: str | None = None
    updated_at: str | None = None


class ProducerToolEvent(BaseModel):
    phase: Literal["started", "completed", "error"]
    tool_name: str
    message: str
    args: dict[str, Any] = Field(default_factory=dict)


class ProducerAgentResult(BaseModel):
    message: str
    session: CoreSession
    tool_name: str | None = None
    tool_error: str | None = None
    tool_events: list[ProducerToolEvent] = Field(default_factory=list)
