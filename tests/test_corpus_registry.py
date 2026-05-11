from __future__ import annotations

from datetime import datetime, timezone

from storylab.rag_lab.corpus_registry import CorpusRegistry
from storylab.rag_lab.models import CorpusInfo


def test_corpus_registry_writes_reads_and_lists_metadata(tmp_path):
    registry = CorpusRegistry(tmp_path / "corpora")
    info = CorpusInfo(
        corpus_id="anna-karenina",
        title="Anna Karenina",
        author="Leo Tolstoy",
        language="en",
        source_path=str(tmp_path / "source.txt"),
        vector_store_path=str(tmp_path / "vector_store"),
        embedding_model="deterministic-hash-v1",
        splitter_config={"chunk_size": 1000, "chunk_overlap": 150},
        chunk_count=2,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="ready",
    )

    registry.save_info(info)

    assert registry.exists("anna-karenina")
    assert registry.load_info("anna-karenina") == info
    assert registry.list_infos() == [info]
