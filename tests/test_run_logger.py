from __future__ import annotations

import json

from storylab.rag_lab.run_logger import save_experiment_log


def test_experiment_log_is_written(tmp_path):
    path = save_experiment_log({"corpus_id": "c1", "actor_output": "hello"}, tmp_path)

    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["corpus_id"] == "c1"
    assert data["actor_output"] == "hello"
    assert "timestamp" in data
