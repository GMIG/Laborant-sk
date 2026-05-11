from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.config import load_settings
from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.models import CorpusInfo, RetrievedChunk
from storylab.rag_lab.run_logger import save_experiment_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve source chunks from a StoryLab corpus."
    )
    parser.add_argument("--corpus-id", required=True)
    query_source = parser.add_mutually_exclusive_group(required=True)
    query_source.add_argument("--query")
    query_source.add_argument(
        "--rehearsal-pre-read-log",
        type=Path,
        help="Path to a saved runs/rehearsal_pre_read JSON file.",
    )
    parser.add_argument(
        "--query-number",
        type=int,
        default=1,
        help="1-based query number to use from --rehearsal-pre-read-log. Default: 1.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save retrieval parameters and results to a timestamped JSON log.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional log directory. Defaults to runs/rag_lab from settings.",
    )
    parser.add_argument(
        "--show-info",
        action="store_true",
        help="Print retrieval diagnostics together with results.",
    )
    return parser.parse_args()


def load_query_from_rehearsal_pre_read_log(
    path: Path | str,
    query_number: int,
) -> tuple[str, dict[str, Any]]:
    if query_number < 1:
        raise ValueError("--query-number must be 1 or greater.")

    log_path = Path(path)
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    query_plan = payload.get("query_plan")
    if not isinstance(query_plan, dict):
        raise ValueError("Rehearsal pre-read log does not contain query_plan.")

    items = query_plan.get("items")
    if not isinstance(items, list):
        raise ValueError("Rehearsal pre-read log query_plan does not contain items.")
    if query_number > len(items):
        raise ValueError(
            f"--query-number {query_number} is out of range; log contains {len(items)} queries."
        )

    item = items[query_number - 1]
    if not isinstance(item, dict) or not isinstance(item.get("query"), str):
        raise ValueError(f"Query item {query_number} does not contain a text query.")

    source_info = {
        "mode": "rehearsal_pre_read_query",
        "log_path": str(log_path),
        "query_number": query_number,
        "query_id": query_plan.get("query_id"),
        "selected_category": item.get("selected_category"),
        "why_this_category": item.get("why_this_category"),
        "pre_read_input": payload.get("pre_read_info", {}).get("input"),
    }
    return item["query"], source_info


def build_retrieval_info(
    *,
    corpus_info: CorpusInfo,
    query: str,
    top_k: int,
    filters: dict[str, Any] | None = None,
    query_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "query": {
            "mode": query_source["mode"] if query_source else "raw_text",
            "text": query,
            "top_k": top_k,
            "filters": filters,
            "source": query_source,
        },
        "corpus": {
            "corpus_id": corpus_info.corpus_id,
            "title": corpus_info.title,
            "author": corpus_info.author,
            "language": corpus_info.language,
            "chunk_count": corpus_info.chunk_count,
            "source_path": corpus_info.source_path,
            "vector_store_path": corpus_info.vector_store_path,
            "created_at": corpus_info.created_at,
            "status": corpus_info.status,
        },
        "embedding": {
            "model": corpus_info.embedding_model,
        },
        "chunking": corpus_info.splitter_config,
    }


def build_retrieval_log_payload(
    *,
    retrieval_info: dict[str, Any],
    chunks: list[RetrievedChunk],
) -> dict[str, Any]:
    return {
        "run_type": "retrieval",
        "retrieval_info": retrieval_info,
        "retrieved_chunks": chunks,
    }


def main() -> None:
    args = parse_args()
    settings = load_settings()
    service = CorpusService(settings=settings)
    corpus_info = service.registry.load_info(args.corpus_id)
    if args.rehearsal_pre_read_log:
        query, query_source = load_query_from_rehearsal_pre_read_log(
            args.rehearsal_pre_read_log,
            args.query_number,
        )
    else:
        query = args.query
        query_source = None

    chunks = service.retrieve(args.corpus_id, query, top_k=args.top_k)
    retrieval_info = build_retrieval_info(
        corpus_info=corpus_info,
        query=query,
        top_k=args.top_k,
        query_source=query_source,
    )

    if args.save_log:
        log_path = save_experiment_log(
            build_retrieval_log_payload(
                retrieval_info=retrieval_info,
                chunks=chunks,
            ),
            runs_dir=Path(args.log_dir) if args.log_dir else settings.rag_runs_dir,
        )
        print(f"Retrieval log saved to {log_path}", file=sys.stderr)

    if args.show_info:
        output: Any = {
            "retrieval_info": retrieval_info,
            "results": [chunk.model_dump(mode="json") for chunk in chunks],
        }
    else:
        output = [chunk.model_dump(mode="json") for chunk in chunks]

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
