from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storylab.rag_lab.corpus_service import CorpusService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a local text corpus into StoryLab RAG Lab."
    )
    parser.add_argument(
        "--source", required=True, help="Path to a local .txt source file."
    )
    parser.add_argument("--title", required=True, help="Corpus title.")
    parser.add_argument("--author", default=None, help="Corpus author, if known.")
    parser.add_argument("--language", default="unknown", help="Corpus language.")
    parser.add_argument("--corpus-id", default=None, help="Optional durable corpus id.")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Limit active ingestion to the first N characters after optional cleaning.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable Gutenberg header/footer stripping and hard-wrap cleanup.",
    )
    add_log_level_argument(parser)
    return parser.parse_args(argv)


async def _run_ingest(
    args: argparse.Namespace,
    settings: Settings | None = None,
) -> None:
    service = CorpusService(settings=settings)
    info = await service.create_corpus(
        source_path=args.source,
        title=args.title,
        author=args.author,
        language=args.language,
        corpus_id=args.corpus_id,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        max_chars=args.max_chars,
        clean_source=not args.no_clean,
    )
    print(json.dumps(info.model_dump(mode="json"), indent=2))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_runtime_logging(args.log_level)
    settings = load_settings()
    log_config_ready(settings)
    asyncio.run(_run_ingest(args, settings))


if __name__ == "__main__":
    main()
