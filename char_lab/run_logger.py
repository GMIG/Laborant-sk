from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _jsonable(value: Any) -> Any:
    return jsonable(value)


def save_experiment_log(
    payload: dict[str, Any], runs_dir: Path | str = "runs/rag_lab"
) -> Path:
    target_dir = Path(runs_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:8]
    path = target_dir / f"{timestamp}_{short_id}.json"
    full_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    path.write_text(
        json.dumps(_jsonable(full_payload), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return path
