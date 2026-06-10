from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


LLMProvider = Literal["openrouter", "ollama"]


class LLMSettings(BaseModel):
    provider: LLMProvider | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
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


RehearsalResultStatus = Literal["complete", "legacy_instruction_only"]


class ActorRehearsalResult(BaseModel):
    actor_id: str
    source_corpus_id: str
    status: RehearsalResultStatus

    retrieval_top_k: int | None = None
    evidence_category_count: int | None = None

    pre_read_query: RehearsalQuery | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    post_read_instruction: ActorRehearsalInstruction

    @model_validator(mode="after")
    def _validate_provenance(self) -> ActorRehearsalResult:
        for source in self.post_read_instruction.supporting_sources:
            if source.actor_id != self.actor_id:
                raise ValueError(
                    "post-read supporting source actor_id must match result actor_id"
                )
            if source.corpus_id != self.source_corpus_id:
                raise ValueError(
                    "post-read supporting source corpus_id must match result source_corpus_id"
                )

        if self.status == "legacy_instruction_only":
            if (
                self.retrieval_top_k is not None
                or self.evidence_category_count is not None
                or self.pre_read_query is not None
                or self.retrieved_chunks
            ):
                raise ValueError(
                    "legacy rehearsal results cannot contain retrieval provenance"
                )
            return self

        if self.retrieval_top_k is None or self.retrieval_top_k <= 0:
            raise ValueError(
                "complete rehearsal result retrieval_top_k must be positive"
            )
        if self.evidence_category_count is None or self.evidence_category_count <= 0:
            raise ValueError(
                "complete rehearsal result evidence_category_count must be positive"
            )
        if self.pre_read_query is None:
            raise ValueError("complete rehearsal result must contain pre_read_query")
        if self.pre_read_query.actor_id != self.actor_id:
            raise ValueError("pre-read query actor_id must match result actor_id")
        if self.pre_read_query.source_corpus_id != self.source_corpus_id:
            raise ValueError(
                "pre-read query source_corpus_id must match result source_corpus_id"
            )

        chunk_keys: set[tuple[str, str]] = set()
        for chunk in self.retrieved_chunks:
            if chunk.corpus_id != self.source_corpus_id:
                raise ValueError(
                    "retrieved chunk corpus_id must match result source_corpus_id"
                )
            chunk_keys.add((chunk.corpus_id, chunk.chunk_id))
        for source in self.post_read_instruction.supporting_sources:
            if (source.corpus_id, source.chunk_id) not in chunk_keys:
                raise ValueError(
                    "post-read supporting source must identify a retrieved chunk"
                )
        return self


SessionStatus = Literal["draft", "ready", "take_completed"]


class CoreSession(BaseModel):
    session_id: str
    status: SessionStatus = "draft"

    scene: Scene
    actors: list[ActorConfig]
    director: DirectorConfig | None = None

    default_max_turns: int | None = None
    rehearsal_top_k: int | None = None
    rehearsal_evidence_category_count: int | None = None

    rehearsal_results: list[ActorRehearsalResult] = Field(default_factory=list)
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
