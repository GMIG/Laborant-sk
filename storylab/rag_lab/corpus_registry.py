from __future__ import annotations

from pathlib import Path

from storylab.rag_lab.models import CorpusInfo


class CorpusRegistry:
    def __init__(self, corpora_dir: Path | str = "corpora") -> None:
        self.corpora_dir = Path(corpora_dir)

    def corpus_dir(self, corpus_id: str) -> Path:
        return self.corpora_dir / corpus_id

    def info_path(self, corpus_id: str) -> Path:
        return self.corpus_dir(corpus_id) / "corpus_info.json"

    def save_info(self, corpus_info: CorpusInfo) -> None:
        path = self.info_path(corpus_info.corpus_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(corpus_info.model_dump_json(indent=2), encoding="utf-8")

    def load_info(self, corpus_id: str) -> CorpusInfo:
        path = self.info_path(corpus_id)
        if not path.exists():
            raise FileNotFoundError(
                f"Corpus info not found for corpus_id={corpus_id!r}"
            )
        return CorpusInfo.model_validate_json(path.read_text(encoding="utf-8"))

    def list_infos(self) -> list[CorpusInfo]:
        infos: list[CorpusInfo] = []
        if not self.corpora_dir.exists():
            return infos

        for path in sorted(self.corpora_dir.glob("*/corpus_info.json")):
            infos.append(
                CorpusInfo.model_validate_json(path.read_text(encoding="utf-8"))
            )
        return infos

    def exists(self, corpus_id: str) -> bool:
        return self.info_path(corpus_id).exists()
