from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed.
    load_dotenv = None


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "AGENTS.MD").exists() or (path / "AGENTS.md").exists():
            return path
    return current


class Settings(BaseModel):
    project_root: Path = Field(default_factory=find_project_root)
    corpora_dir: Path = Path("corpora")
    rag_runs_dir: Path = Path("runs") / "rag_lab"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str | None = None
    rehearsal_pre_read_query_model: str | None = None
    rehearsal_post_read_model: str | None = None
    embedding_model: str | None = None
    fallback_embedding_model: str = "deterministic-hash-v1"
    max_tokens: int = 800
    temperature: float = 0.2
    rehearsal_pre_read_query_count: int = Field(default=3, ge=1, le=12)
    rehearsal_retrieval_top_k: int = Field(default=3, ge=1)

    def model_post_init(self, __context: object) -> None:
        if not self.corpora_dir.is_absolute():
            self.corpora_dir = self.project_root / self.corpora_dir
        if not self.rag_runs_dir.is_absolute():
            self.rag_runs_dir = self.project_root / self.rag_runs_dir

    @property
    def has_chat_model(self) -> bool:
        return bool(self.openrouter_api_key and self.chat_model)

    @property
    def has_rehearsal_pre_read_query_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_pre_read_query_model)

    @property
    def has_rehearsal_post_read_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_post_read_model)

    @property
    def has_remote_embedding_model(self) -> bool:
        return bool(self.openrouter_api_key and self.embedding_model)

    @property
    def active_embedding_model(self) -> str:
        return self.embedding_model or self.fallback_embedding_model


def load_settings(project_root: Path | None = None) -> Settings:
    root = (project_root or find_project_root()).resolve()
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)

    return Settings(
        project_root=root,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL")
        or "https://openrouter.ai/api/v1",
        chat_model=os.getenv("STORYLAB_CHAT_MODEL") or None,
        rehearsal_pre_read_query_model=os.getenv("REHEARSAL_PRE_READ_QUERY_MODEL")
        or None,
        rehearsal_post_read_model=os.getenv("REHEARSAL_POST_READ_MODEL") or None,
        embedding_model=os.getenv("STORYLAB_EMBEDDING_MODEL") or None,
        rehearsal_retrieval_top_k=int(
            os.getenv("REHEARSAL_RETRIEVAL_TOP_K") or "3"
        ),
    )
