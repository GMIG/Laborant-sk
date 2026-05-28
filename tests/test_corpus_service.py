from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("langchain_chroma")

from storylab.rag_lab.async_limits import AsyncLimits
from storylab.rag_lab.config import Settings
from storylab.rag_lab.corpus_service import CorpusIndex, CorpusService
from storylab.rag_lab.corpus_registry import CorpusRegistry
from storylab.rag_lab.models import CorpusInfo, RetrievedChunk


def _run(coro):
    return asyncio.run(coro)


def test_ingest_and_retrieve_returns_chunk_metadata(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text(
        (
            "Anna fears emotional exposure and speaks with restraint. "
            "Vronsky notices the tension in her voice.\n\n"
            "A separate room contains a letter, a table, and quiet footsteps."
        ),
        encoding="utf-8",
    )
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    info = _run(
        service.create_corpus(
            source_path=source,
            title="Tiny Test",
            corpus_id="tiny-test",
            chunk_size=80,
            chunk_overlap=10,
        )
    )
    chunks = _run(
        service.retrieve(info.corpus_id, "Anna emotional exposure voice", top_k=2)
    )

    assert chunks
    assert chunks[0].corpus_id == "tiny-test"
    assert chunks[0].chunk_id.startswith("chunk_")
    assert chunks[0].metadata["corpus_id"] == "tiny-test"
    assert "title" not in chunks[0].metadata
    assert "author" not in chunks[0].metadata
    assert "language" not in chunks[0].metadata
    assert "source_path" not in chunks[0].metadata


def test_ingest_can_limit_active_corpus_by_character_count(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text(
        "Alpha appears in the first part. " + "Beta appears only after the limit.",
        encoding="utf-8",
    )
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    info = _run(
        service.create_corpus(
            source_path=source,
            title="Limited Test",
            corpus_id="limited-test",
            chunk_size=100,
            chunk_overlap=0,
            max_chars=32,
            clean_source=False,
        )
    )
    stored_source = settings.corpora_dir / info.corpus_id / "source.txt"
    chunks_jsonl = settings.corpora_dir / info.corpus_id / "chunks.jsonl"

    assert (
        stored_source.read_text(encoding="utf-8") == "Alpha appears in the first part."
    )
    assert "Beta" not in chunks_jsonl.read_text(encoding="utf-8")
    assert info.splitter_config["max_chars"] == 32


def test_failed_ingest_removes_created_corpus_directory(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("Alpha appears in the source.", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    with pytest.raises(ValueError, match="Source file produced no chunks"):
        _run(
            service.create_corpus(
                source_path=source,
                title="Retry Test",
                corpus_id="retry-test",
                chunk_size=100,
                chunk_overlap=0,
                max_chunks=0,
                clean_source=False,
            )
        )

    assert not (settings.corpora_dir / "retry-test").exists()

    info = _run(
        service.create_corpus(
            source_path=source,
            title="Retry Test",
            corpus_id="retry-test",
            chunk_size=100,
            chunk_overlap=0,
            clean_source=False,
        )
    )

    assert info.corpus_id == "retry-test"


def test_ingest_logs_safe_summary_without_source_content(tmp_path, caplog):
    source = tmp_path / "source.txt"
    source.write_text("SECRET SOURCE CONTENT", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(settings=settings)

    with caplog.at_level(logging.INFO, logger="storylab.rag_lab.corpus_service"):
        _run(
            service.create_corpus(
                source_path=source,
                title="Logged Test",
                corpus_id="logged-test",
                chunk_size=100,
                chunk_overlap=0,
                clean_source=False,
            )
        )

    assert (
        "corpus.ingest.start corpus_id=logged-test "
        "embedding_model=deterministic-hash-v1"
        in caplog.text
    )
    assert "corpus.ingest.end corpus_id=logged-test chunks=1" in caplog.text
    assert "SECRET SOURCE CONTENT" not in caplog.text


def test_ingest_error_log_excludes_source_path(tmp_path, caplog):
    missing_source = tmp_path / "SECRET-missing-source.txt"
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
    )
    service = CorpusService(settings=settings)

    with caplog.at_level(logging.WARNING, logger="storylab.rag_lab.corpus_service"):
        with pytest.raises(ValueError, match="Source file does not exist"):
            _run(
                service.create_corpus(
                    source_path=missing_source,
                    title="Missing Test",
                    corpus_id="missing-test",
                )
            )

    assert "corpus.ingest.error corpus_id=missing-test error=ValueError" in caplog.text
    assert "SECRET-missing-source" not in caplog.text


def test_retrieve_awaits_async_corpus_index(tmp_path, monkeypatch):
    settings = Settings(project_root=tmp_path, corpora_dir=tmp_path / "corpora")
    service = CorpusService(settings=settings)
    chunk = RetrievedChunk(corpus_id="tiny", chunk_id="chunk_1", text="text")

    class FakeIndex:
        async def retrieve(self, query, top_k=3, filters=None, limits=None):
            assert query == "pressure"
            return [chunk]

    monkeypatch.setattr(service, "load_corpus", lambda corpus_id: FakeIndex())

    assert _run(service.retrieve("tiny", "pressure")) == [chunk]


def test_corpus_index_retrieval_obeys_shared_limit(tmp_path, monkeypatch):
    settings = Settings(
        project_root=tmp_path,
        max_concurrent_retrievals=1,
    )
    info = CorpusInfo(
        corpus_id="tiny",
        title="Tiny",
        source_path=str(tmp_path / "source.txt"),
        vector_store_path=str(tmp_path / "vector_store"),
        embedding_model="deterministic-hash-v1",
        splitter_config={},
        chunk_count=1,
        created_at="2026-05-27T00:00:00+00:00",
    )
    index = CorpusIndex(info, settings)
    lock = threading.Lock()
    first_entered = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0

    def fake_retrieve(query, top_k=3, filters=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            first_entered.set()
        release.wait()
        with lock:
            active -= 1
        return []

    monkeypatch.setattr(index, "_retrieve_sync", fake_retrieve)

    async def scenario():
        limits = AsyncLimits.from_settings(settings)
        first = asyncio.create_task(index.retrieve("one", limits=limits))
        await asyncio.to_thread(first_entered.wait)
        second = asyncio.create_task(index.retrieve("two", limits=limits))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(first, second)

    asyncio.run(scenario())
    assert peak == 1


def test_corpus_index_serializes_retrievals_for_same_vector_store(
    tmp_path, monkeypatch
):
    settings = Settings(
        project_root=tmp_path,
        max_concurrent_retrievals=2,
    )
    info = CorpusInfo(
        corpus_id="tiny",
        title="Tiny",
        source_path=str(tmp_path / "source.txt"),
        vector_store_path=str(tmp_path / "vector_store"),
        embedding_model="deterministic-hash-v1",
        splitter_config={},
        chunk_count=1,
        created_at="2026-05-27T00:00:00+00:00",
    )
    index = CorpusIndex(info, settings)
    state_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()
    entered: list[str] = []
    active = 0
    peak = 0

    class FakeStore:
        def similarity_search_with_score(self, query, **kwargs):
            nonlocal active, peak
            del kwargs
            with state_lock:
                active += 1
                peak = max(peak, active)
                entered.append(query)
                if query == "one":
                    first_entered.set()
            if query == "one":
                assert release_first.wait(timeout=2)
            with state_lock:
                active -= 1
            document = SimpleNamespace(
                metadata={"corpus_id": "tiny", "chunk_id": f"chunk-{query}"},
                page_content=f"text {query}",
            )
            return [(document, 0.1)]

    monkeypatch.setattr(index, "_vector_store", lambda: FakeStore())

    async def scenario():
        limits = AsyncLimits.from_settings(settings)
        first = asyncio.create_task(index.retrieve("one", limits=limits))
        assert await asyncio.to_thread(first_entered.wait, 2)
        second = asyncio.create_task(index.retrieve("two", limits=limits))
        try:
            await asyncio.sleep(0.05)
            assert entered == ["one"]
        finally:
            release_first.set()
        await asyncio.gather(first, second)

    asyncio.run(scenario())
    assert peak == 1
    assert entered == ["one", "two"]
