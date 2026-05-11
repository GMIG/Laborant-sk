from __future__ import annotations

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("langchain_chroma")

from storylab.rag_lab.config import Settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.corpus_registry import CorpusRegistry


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
        rag_runs_dir=tmp_path / "runs" / "rag_lab",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    info = service.create_corpus(
        source_path=source,
        title="Tiny Test",
        corpus_id="tiny-test",
        chunk_size=80,
        chunk_overlap=10,
    )
    chunks = service.retrieve(info.corpus_id, "Anna emotional exposure voice", top_k=2)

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
        rag_runs_dir=tmp_path / "runs" / "rag_lab",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    info = service.create_corpus(
        source_path=source,
        title="Limited Test",
        corpus_id="limited-test",
        chunk_size=100,
        chunk_overlap=0,
        max_chars=32,
        clean_source=False,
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
        rag_runs_dir=tmp_path / "runs" / "rag_lab",
    )
    service = CorpusService(
        settings=settings, registry=CorpusRegistry(settings.corpora_dir)
    )

    with pytest.raises(ValueError, match="Source file produced no chunks"):
        service.create_corpus(
            source_path=source,
            title="Retry Test",
            corpus_id="retry-test",
            chunk_size=100,
            chunk_overlap=0,
            max_chunks=0,
            clean_source=False,
        )

    assert not (settings.corpora_dir / "retry-test").exists()

    info = service.create_corpus(
        source_path=source,
        title="Retry Test",
        corpus_id="retry-test",
        chunk_size=100,
        chunk_overlap=0,
        clean_source=False,
    )

    assert info.corpus_id == "retry-test"
