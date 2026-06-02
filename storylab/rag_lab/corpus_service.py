from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from storylab.rag_lab.async_limits import AsyncLimits
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.corpus_cleaner import clean_corpus_text
from storylab.rag_lab.corpus_registry import CorpusRegistry
from storylab.rag_lab.embeddings import get_embedding_function
from storylab.rag_lab.models import CorpusInfo, RetrievedChunk, ValidationResult
from storylab.rag_lab.runtime_logging import duration_ms


logger = logging.getLogger(__name__)
_CHROMA_LOCKS_GUARD = threading.Lock()
_CHROMA_LOCKS: dict[str, threading.Lock] = {}


def _chroma_store_lock(vector_store_path: Path | str) -> threading.Lock:
    key = str(Path(vector_store_path).resolve())
    with _CHROMA_LOCKS_GUARD:
        if key not in _CHROMA_LOCKS:
            _CHROMA_LOCKS[key] = threading.Lock()
        return _CHROMA_LOCKS[key]


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "corpus"


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)
    except Exception:
        step = max(1, chunk_size - chunk_overlap)
        return [text[index : index + chunk_size] for index in range(0, len(text), step)]


def release_chroma_store(store: Any) -> None:
    """Release Chroma file handles in short-lived CLI/test processes."""
    client = getattr(store, "_client", None)
    close = getattr(client, "close", None)
    if callable(close):
        close()
        return

    identifier = getattr(client, "_identifier", None)
    if identifier:
        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient._release_system(identifier)
        except Exception:
            pass


class CorpusIndex:
    def __init__(self, corpus_info: CorpusInfo, settings: Settings) -> None:
        self.corpus_info = corpus_info
        self.settings = settings

    @property
    def corpus_id(self) -> str:
        return self.corpus_info.corpus_id

    def _vector_store(self):
        from langchain_chroma import Chroma

        return Chroma(
            persist_directory=self.corpus_info.vector_store_path,
            embedding_function=get_embedding_function(self.settings),
        )

    def _retrieve_sync(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Retrieval query must not be empty.")

        with _chroma_store_lock(self.corpus_info.vector_store_path):
            store = self._vector_store()
            kwargs: dict[str, Any] = {"k": top_k}
            if filters:
                kwargs["filter"] = filters

            try:
                docs_and_scores = store.similarity_search_with_score(query, **kwargs)
            finally:
                release_chroma_store(store)

        chunks: list[RetrievedChunk] = []
        for document, score in docs_and_scores:
            metadata = dict(document.metadata)
            chunk_id = str(metadata.get("chunk_id", "unknown"))
            chunks.append(
                RetrievedChunk(
                    corpus_id=str(metadata.get("corpus_id", self.corpus_id)),
                    chunk_id=chunk_id,
                    text=document.page_content,
                    score=float(score) if score is not None else None,
                    metadata=metadata,
                )
            )
        return chunks

    async def retrieve(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        active_limits = limits or AsyncLimits.from_settings(self.settings)
        async with active_limits.retrievals:
            return await asyncio.to_thread(
                self._retrieve_sync,
                query,
                top_k,
                filters,
            )


class CorpusService:
    def __init__(
        self,
        settings: Settings | None = None,
        registry: CorpusRegistry | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.registry = registry or CorpusRegistry(self.settings.corpora_dir)

    async def create_corpus(
        self,
        source_path: Path | str,
        title: str,
        author: str | None = None,
        language: str = "unknown",
        corpus_id: str | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        max_chunks: int | None = None,
        max_chars: int | None = None,
        clean_source: bool = True,
        *,
        limits: AsyncLimits | None = None,
    ) -> CorpusInfo:
        active_limits = limits or AsyncLimits.from_settings(self.settings)
        started_at = perf_counter()
        source = Path(source_path)
        resolved_corpus_id = slugify(corpus_id or title or source.stem)
        logger.info(
            "corpus.ingest.start corpus_id=%s embedding_model=%s",
            resolved_corpus_id,
            self.settings.active_embedding_model,
        )
        validation = self.validate_source(source, chunk_size, chunk_overlap, max_chars)
        if not validation.success:
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=ValueError duration_ms=%s",
                resolved_corpus_id,
                duration_ms(started_at),
            )
            raise ValueError("; ".join(validation.errors))

        if self.registry.exists(resolved_corpus_id):
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=FileExistsError duration_ms=%s",
                resolved_corpus_id,
                duration_ms(started_at),
            )
            raise FileExistsError(f"Corpus already exists: {resolved_corpus_id}")

        corpus_dir = self.registry.corpus_dir(resolved_corpus_id)
        vector_store_path = corpus_dir / "vector_store"
        created_corpus_dir = False
        saved_info = False
        try:
            corpus_dir.mkdir(parents=True, exist_ok=False)
            created_corpus_dir = True

            text = source.read_text(encoding="utf-8-sig")
            if clean_source:
                text = clean_corpus_text(text)
            if max_chars is not None:
                text = text[:max_chars]
            chunks = split_text(
                text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            if max_chunks is not None:
                chunks = chunks[:max_chunks]
            if not chunks:
                raise ValueError("Source file produced no chunks.")

            stored_source = corpus_dir / "source.txt"
            stored_source.write_text(text, encoding="utf-8")

            documents: list[Document] = []
            chunk_ids: list[str] = []
            chunks_path = corpus_dir / "chunks.jsonl"
            with chunks_path.open("w", encoding="utf-8") as handle:
                for index, chunk_text in enumerate(chunks):
                    chunk_id = f"chunk_{index:05d}"
                    metadata = {
                        "corpus_id": resolved_corpus_id,
                        "chunk_id": chunk_id,
                        "chunk_index": index,
                    }
                    documents.append(
                        Document(page_content=chunk_text, metadata=metadata)
                    )
                    chunk_ids.append(chunk_id)
                    handle.write(
                        json.dumps(
                            {
                                "chunk_id": chunk_id,
                                "text": chunk_text,
                                "metadata": metadata,
                            },
                            ensure_ascii=True,
                        )
                        + "\n"
                    )

            async with active_limits.ingestions:
                await asyncio.to_thread(
                    self._create_vector_store_sync,
                    documents,
                    chunk_ids,
                    vector_store_path,
                )

            info = CorpusInfo(
                corpus_id=resolved_corpus_id,
                title=title,
                author=author,
                language=language,
                source_path=str(stored_source),
                vector_store_path=str(vector_store_path),
                embedding_model=self.settings.active_embedding_model,
                splitter_config={
                    "type": "RecursiveCharacterTextSplitter",
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "max_chunks": max_chunks,
                    "max_chars": max_chars,
                    "clean_source": clean_source,
                },
                chunk_count=len(chunks),
                created_at=datetime.now(timezone.utc).isoformat(),
                status="ready",
            )
            self.registry.save_info(info)
            saved_info = True
            logger.info(
                "corpus.ingest.end corpus_id=%s chunks=%s embedding_model=%s "
                "duration_ms=%s",
                resolved_corpus_id,
                len(chunks),
                self.settings.active_embedding_model,
                duration_ms(started_at),
            )
            return info
        except Exception as exc:
            if created_corpus_dir and not saved_info:
                shutil.rmtree(corpus_dir, ignore_errors=True)
            logger.warning(
                "corpus.ingest.error corpus_id=%s error=%s duration_ms=%s",
                resolved_corpus_id,
                type(exc).__name__,
                duration_ms(started_at),
            )
            raise

    def _create_vector_store_sync(
        self,
        documents: list[Document],
        chunk_ids: list[str],
        vector_store_path: Path,
    ) -> None:
        from langchain_chroma import Chroma

        with _chroma_store_lock(vector_store_path):
            store = Chroma.from_documents(
                documents=documents,
                embedding=get_embedding_function(self.settings),
                ids=chunk_ids,
                persist_directory=str(vector_store_path),
            )
            try:
                persist = getattr(store, "persist", None)
                if callable(persist):
                    persist()
            finally:
                release_chroma_store(store)

    def load_corpus(self, corpus_id: str) -> CorpusIndex:
        return CorpusIndex(self.registry.load_info(corpus_id), self.settings)

    def list_corpora(self) -> list[CorpusInfo]:
        return self.registry.list_infos()

    def validate_corpus(self, corpus_id: str) -> ValidationResult:
        errors: list[str] = []
        try:
            info = self.registry.load_info(corpus_id)
        except FileNotFoundError as exc:
            return ValidationResult(success=False, errors=[str(exc)])

        for path_value in [info.source_path, info.vector_store_path]:
            if not Path(path_value).exists():
                errors.append(f"Missing path: {path_value}")

        return ValidationResult(success=not errors, errors=errors)

    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        return await self.load_corpus(corpus_id).retrieve(
            query=query,
            top_k=top_k,
            filters=filters,
            limits=limits,
        )

    @staticmethod
    def validate_source(
        source: Path,
        chunk_size: int,
        chunk_overlap: int,
        max_chars: int | None = None,
    ) -> ValidationResult:
        errors: list[str] = []
        if not source.exists():
            errors.append(f"Source file does not exist: {source}")
        elif not source.is_file():
            errors.append(f"Source path is not a file: {source}")
        if chunk_size <= 0:
            errors.append("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            errors.append("chunk_overlap must be greater than or equal to 0.")
        if chunk_overlap >= chunk_size:
            errors.append("chunk_overlap must be smaller than chunk_size.")
        if max_chars is not None and max_chars <= 0:
            errors.append("max_chars must be greater than 0 when provided.")
        return ValidationResult(success=not errors, errors=errors)
