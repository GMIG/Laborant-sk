from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LLMSettings(BaseModel):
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


class ActorPromptInput(BaseModel):
    actor_name: str
    scene_setup: str
    director_instruction: str
    source_fragments: list[RetrievedChunk] = Field(default_factory=list)
    recent_dialogue: str | None = None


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
    turns: list[ActorTurn] = Field(default_factory=list)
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

    @model_validator(mode="before")
    @classmethod
    def _translate_legacy_llm_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        values = dict(data)
        updates: dict[str, Any] = {}
        if values.get("model_name") is not None:
            updates["model"] = values["model_name"]
        values.pop("model_name", None)
        if values.get("temperature") is not None:
            updates["temperature"] = values["temperature"]
        values.pop("temperature", None)
        if not updates:
            return values

        current = values.get("llm_settings", {})
        if isinstance(current, LLMSettings):
            current_data = current.model_dump()
        elif isinstance(current, dict):
            current_data = dict(current)
        else:
            current_data = {}
        current_data.update(updates)
        values["llm_settings"] = current_data
        return values

    @property
    def model_name(self) -> str | None:
        return self.llm_settings.model if self.llm_settings else None

    @model_name.setter
    def model_name(self, value: str | None) -> None:
        settings = self.llm_settings or LLMSettings()
        self.llm_settings = settings.model_copy(update={"model": value})

    @property
    def temperature(self) -> float | None:
        return self.llm_settings.temperature if self.llm_settings else None

    @temperature.setter
    def temperature(self, value: float | None) -> None:
        settings = self.llm_settings or LLMSettings()
        self.llm_settings = settings.model_copy(update={"temperature": value})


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


class RehearsalRun(BaseModel):
    rehearsal_run_id: str
    session_id: str
    status: Literal["completed"]
    actor_results: list[ActorRehearsalInstruction] = Field(default_factory=list)
    model_names: dict[str, str | None] = Field(default_factory=dict)
    log_path: str | None = None
    created_at: str
    completed_at: str | None = None


class SessionState(BaseModel):
    session_id: str
    status: str = "draft"
    scene: Scene
    actors: list[ActorConfig]
    director: DirectorConfig | None = None
    rehearsal_runs: list[RehearsalRun] = Field(default_factory=list)
    actor_session_memory: list[dict[str, Any]] = Field(default_factory=list)
    current_prompt_templates: list[dict[str, Any]] = Field(default_factory=list)
    latest_accepted_take_id: str | None = None
