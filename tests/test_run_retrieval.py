from __future__ import annotations

from datetime import datetime, timezone
import json

from scripts.run_retrieval import (
    build_retrieval_info,
    build_retrieval_log_payload,
    load_query_from_rehearsal_pre_read_log,
)
from storylab.rag_lab.models import CorpusInfo, RetrievedChunk


def test_retrieval_info_records_corpus_query_embedding_and_scoring():
    corpus_info = CorpusInfo(
        corpus_id="c1",
        title="Corpus One",
        author="Author",
        language="en",
        source_path="corpora/c1/source.txt",
        vector_store_path="corpora/c1/vector_store",
        embedding_model="text-embedding-3-small",
        splitter_config={"chunk_size": 1000, "chunk_overlap": 150, "max_chars": 20000},
        chunk_count=12,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    info = build_retrieval_info(corpus_info=corpus_info, query="Olenka grief", top_k=3)

    assert info["query"]["mode"] == "raw_text"
    assert info["query"]["text"] == "Olenka grief"
    assert info["query"]["top_k"] == 3
    assert info["query"]["source"] is None
    assert info["corpus"]["corpus_id"] == "c1"
    assert info["corpus"]["chunk_count"] == 12
    assert info["embedding"]["model"] == "text-embedding-3-small"
    assert info["chunking"]["max_chars"] == 20000


def test_retrieval_log_payload_records_parameters_and_ranked_results():
    chunks = [
        RetrievedChunk(
            corpus_id="c1",
            chunk_id="chunk_00001",
            text="First result",
            score=0.1,
            metadata={"chunk_index": 1},
        )
    ]

    retrieval_info = {
        "query": {
            "mode": "raw_text",
            "text": "Olenka grief",
            "top_k": 1,
            "filters": None,
        },
        "corpus": {"corpus_id": "c1"},
        "embedding": {"model": "text-embedding-3-small"},
    }

    payload = build_retrieval_log_payload(retrieval_info=retrieval_info, chunks=chunks)

    assert payload["run_type"] == "retrieval"
    assert "corpus_id" not in payload
    assert "query" not in payload
    assert "top_k" not in payload
    assert "retrieved_chunk_ids" not in payload
    assert "model_names" not in payload
    assert payload["retrieval_info"] == retrieval_info
    assert payload["retrieved_chunks"] == chunks


def test_load_query_from_rehearsal_pre_read_log_uses_one_based_query_number(tmp_path):
    log_path = tmp_path / "pre_read.json"
    log_path.write_text(
        json.dumps(
            {
                "run_type": "rehearsal_pre_read_query",
                "pre_read_info": {
                    "input": {
                        "scene_character_name": "Olenka",
                        "based_on_character_name": "Olenka Plemyannikova",
                        "scene": "A room must be cleared.",
                    }
                },
                "query_plan": {
                    "query_id": "query-1",
                    "items": [
                        {
                            "selected_category": "objective_or_need",
                            "why_this_category": "first",
                            "query": "Olenka wants protects preserves",
                        },
                        {
                            "selected_category": "obstacle_or_pressure",
                            "why_this_category": "second",
                            "query": "Olenka pressure blocked by another person",
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    query, source = load_query_from_rehearsal_pre_read_log(log_path, 2)

    assert query == "Olenka pressure blocked by another person"
    assert source["mode"] == "rehearsal_pre_read_query"
    assert source["log_path"] == str(log_path)
    assert source["query_number"] == 2
    assert source["query_id"] == "query-1"
    assert source["selected_category"] == "obstacle_or_pressure"
    assert source["pre_read_input"]["scene_character_name"] == "Olenka"
    assert source["pre_read_input"]["based_on_character_name"] == (
        "Olenka Plemyannikova"
    )


def test_retrieval_info_records_rehearsal_pre_read_query_source():
    corpus_info = CorpusInfo(
        corpus_id="c1",
        title="Corpus One",
        author="Author",
        language="en",
        source_path="corpora/c1/source.txt",
        vector_store_path="corpora/c1/vector_store",
        embedding_model="text-embedding-3-small",
        splitter_config={"chunk_size": 1000},
        chunk_count=12,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    query_source = {
        "mode": "rehearsal_pre_read_query",
        "log_path": "runs/rehearsal_pre_read/example.json",
        "query_number": 1,
    }

    info = build_retrieval_info(
        corpus_info=corpus_info,
        query="Olenka wants protects preserves",
        top_k=3,
        query_source=query_source,
    )

    assert info["query"]["mode"] == "rehearsal_pre_read_query"
    assert info["query"]["source"] == query_source
