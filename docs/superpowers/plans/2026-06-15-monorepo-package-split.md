# Monorepo Package Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the workspace into explicit monorepo packages so Labrat and toy math no longer depend on Character Lab for shared LLM, provider, settings, or runtime helpers.

**Architecture:** First extract neutral infrastructure into `lab_core` while source trees stay in place, then update Labrat and toy math imports, add dependency-boundary tests, add package metadata and README files, and finally move source packages into `packages/*/src`. Character Lab keeps app-specific settings and domain models, but consumes shared infrastructure from `lab_core`.

**Tech Stack:** Python 3.13, Pydantic v2, LangChain core/OpenAI, LangGraph, Streamlit, pytest, ruff, pyright, setuptools editable installs.

---

## Scope Check

This plan implements the approved package split design in
`docs/superpowers/specs/2026-06-15-monorepo-package-split-design.md`.

In scope:

- Create `lab_core` for generic provider, LLM, config, and runtime helpers.
- Remove `labrat_sk -> char_lab` imports.
- Remove `toy_math_domain -> char_lab` imports.
- Keep Character Lab app-specific models and settings in the Character Lab package.
- Add package metadata and package README files.
- Move source trees into `packages/*/src`.
- Keep root `AGENTS.MD`, `docs/superpowers`, `docs/char_lab`, and `docs/labrat` in place.

Out of scope:

- Separate repositories.
- PyPI publication.
- A dynamic Labrat external-domain plugin registry.
- Moving historical superpowers specs/plans.
- Redesigning Labrat workflow behavior or Character Lab behavior.

## File Structure

Create first, before source moves:

- `lab_core/__init__.py`
  - Neutral infrastructure package marker.
- `lab_core/models.py`
  - Owns `LLMProvider` and `LLMSettings`.
- `lab_core/config.py`
  - Owns provider defaults, `ProviderSettings`, project-root discovery,
    settings JSON helpers, path helpers, LLM merge helpers, and provider
    settings loading.
- `lab_core/runtime_logging.py`
  - Owns generic runtime logging helpers, `duration_ms`, `invocation_config`,
    and `LocalInvocationCallback`.
- `lab_core/llm/__init__.py`
  - Exposes LLM package namespace.
- `lab_core/llm/client.py`
  - Owns `build_chat_model`, OpenRouter client caching, and direct Ollama chat.
- `tests/lab_core/test_config.py`
- `tests/lab_core/test_llm_client.py`
- `tests/lab_core/test_runtime_logging.py`
- `tests/test_package_boundaries.py`

Modify before source moves:

- `char_lab/models.py`
  - Import and re-export `LLMProvider` and `LLMSettings` from `lab_core.models`.
- `char_lab/config.py`
  - Use shared `lab_core.config` helpers and `lab_core.models.LLMSettings`.
- `char_lab/runtime_logging.py`
  - Re-export generic helpers and keep Character Lab-specific logger setup and
    `log_config_ready`.
- `char_lab/llm/client.py`
  - Compatibility wrapper around `lab_core.llm.client`.
- `labrat_sk/settings.py`
  - Import `LLMSettings`, `find_project_root`, and `merge_llm_settings` from
    `lab_core`.
- `labrat_sk/planner.py`
  - Use `lab_core.config.ProviderSettings` and `load_provider_settings`.
- `labrat_sk/analyser.py`
  - Use `lab_core.config.ProviderSettings` and `load_provider_settings`.
- `toy_math_domain/runner.py`
  - Use `lab_core.config.load_provider_settings`, `lab_core.models.LLMSettings`,
    `lab_core.llm.client.build_chat_model`, and `lab_core.runtime_logging`.
- `tests/labrat_sk/test_planner.py`
- `tests/labrat_sk/test_settings.py`
- `tests/toy_math_domain/test_runner.py`
- `tests/llm/test_client.py`
- `tests/test_config.py`
- `tests/test_runtime_logging.py`

Create package metadata and docs:

- `packages/lab-core/pyproject.toml`
- `packages/lab-core/README.md`
- `packages/labrat-sk/pyproject.toml`
- `packages/labrat-sk/README.md`
- `packages/toy-math-domain/pyproject.toml`
- `packages/toy-math-domain/README.md`
- `packages/char-lab/pyproject.toml`
- `packages/char-lab/README.md`
- `README.md`

Modify during source moves:

- `pytest.ini`
- `pyrightconfig.json`
- `ruff.toml`
- package source paths under `packages/*/src`
- `tests/test_package_boundaries.py`

## Task 1: Extract `lab_core` Models And Config

**Files:**
- Create: `lab_core/__init__.py`
- Create: `lab_core/models.py`
- Create: `lab_core/config.py`
- Create: `tests/lab_core/test_config.py`
- Modify: `char_lab/models.py`
- Modify: `char_lab/config.py`
- Modify: `labrat_sk/settings.py`
- Modify: `pyrightconfig.json`
- Modify: `tests/test_config.py`
- Modify: `tests/labrat_sk/test_settings.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/lab_core/test_config.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

from lab_core.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_BASE_URL,
    ProviderSettings,
    find_project_root,
    load_provider_settings,
    merge_llm_settings,
    resolve_llm_paths,
    resolve_path,
)
from lab_core.models import LLMSettings


def test_find_project_root_uses_agents_file(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "AGENTS.MD").write_text("# Agents\n", encoding="utf-8")

    assert find_project_root(nested) == root.resolve()


def test_resolve_path_leaves_absolute_paths_unchanged(tmp_path: Path) -> None:
    absolute = tmp_path / "prompt.md"

    assert resolve_path(tmp_path, absolute) == absolute
    assert resolve_path(tmp_path, "prompts/a.md") == tmp_path / "prompts" / "a.md"
    assert resolve_path(tmp_path, None) is None


def test_resolve_llm_paths_resolves_prompt_path(tmp_path: Path) -> None:
    settings = resolve_llm_paths(
        tmp_path,
        LLMSettings(model="model-a", prompt_path=Path("prompts/a.md")),
    )

    assert settings.prompt_path == tmp_path / "prompts" / "a.md"


def test_merge_llm_settings_overrides_only_explicit_values() -> None:
    merged = merge_llm_settings(
        LLMSettings(
            provider="openrouter",
            model="model-a",
            temperature=0,
            max_tokens=100,
        ),
        LLMSettings(model="model-b", temperature=None, max_tokens=200),
    )

    assert merged == LLMSettings(
        provider="openrouter",
        model="model-b",
        temperature=0,
        max_tokens=200,
    )


def test_load_provider_settings_reads_json_and_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": {
                    "openrouter_base_url": "https://openrouter.example.invalid/v1",
                    "ollama_base_url": "http://ollama.example.invalid:11434",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    settings = load_provider_settings(tmp_path)

    assert settings == ProviderSettings(
        project_root=tmp_path.resolve(),
        openrouter_api_key="test-key",
        openrouter_base_url="https://openrouter.example.invalid/v1",
        ollama_base_url="http://ollama.example.invalid:11434",
    )


def test_provider_settings_defaults_are_safe(tmp_path: Path) -> None:
    settings = ProviderSettings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.openrouter_api_key is None
    assert settings.openrouter_base_url == DEFAULT_OPENROUTER_BASE_URL
    assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
```

- [ ] **Step 2: Run config tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core\test_config.py -q
```

Expected: failure because `lab_core` does not exist.

- [ ] **Step 3: Create `lab_core` model and config implementation**

Create `lab_core/__init__.py`:

```python
"""Shared infrastructure for the Lab workspace packages."""
```

Create `lab_core/models.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel


LLMProvider = Literal["openrouter", "ollama"]


class LLMSettings(BaseModel):
    provider: LLMProvider | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    prompt_path: Path | None = None
    reasoning: dict[str, Any] | None = None
```

Create `lab_core/config.py`:

```python
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lab_core.models import LLMSettings

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed.
    load_dotenv = None


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class ProviderSettings(BaseModel):
    project_root: Path = Field(default_factory=lambda: find_project_root())
    openrouter_api_key: str | None = None
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL

    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "AGENTS.MD").exists() or (path / "AGENTS.md").exists():
            return path
    return current


def resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def resolve_llm_paths(project_root: Path, settings: LLMSettings) -> LLMSettings:
    return settings.model_copy(
        update={"prompt_path": resolve_path(project_root, settings.prompt_path)}
    )


def settings_section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


def load_settings_payload(root: Path) -> dict[str, Any]:
    settings_path = root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def merge_llm_settings(
    base: LLMSettings,
    *overrides: LLMSettings | None,
) -> LLMSettings:
    data = base.model_dump()
    for override in overrides:
        if override is None:
            continue
        for key, value in override.model_dump(exclude_none=True).items():
            data[key] = value
    return LLMSettings.model_validate(data)


def load_provider_settings(project_root: Path | None = None) -> ProviderSettings:
    root = (project_root or find_project_root()).resolve()
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)

    payload = load_settings_payload(root)
    provider = settings_section(payload, "provider")
    return ProviderSettings(
        project_root=root,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=(
            os.getenv("OPENROUTER_BASE_URL")
            or provider.get("openrouter_base_url")
            or DEFAULT_OPENROUTER_BASE_URL
        ),
        ollama_base_url=(
            os.getenv("OLLAMA_BASE_URL")
            or provider.get("ollama_base_url")
            or DEFAULT_OLLAMA_BASE_URL
        ),
    )
```

- [ ] **Step 4: Update Character Lab compatibility imports**

In `char_lab/models.py`, replace the local `LLMProvider` and `LLMSettings`
definitions with this import near the top:

```python
from lab_core.models import LLMProvider, LLMSettings
```

Remove these now-duplicated imports from `char_lab/models.py` if no other code
in that file uses them:

```python
from pathlib import Path
```

In `char_lab/config.py`, replace the `LLMSettings` import and duplicated helper
definitions with shared imports:

```python
from lab_core.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_BASE_URL,
    find_project_root,
    load_settings_payload as _load_settings_payload,
    merge_llm_settings,
    resolve_llm_paths as _resolve_llm_paths,
    resolve_path as _resolve_path,
    settings_section as _section,
)
from lab_core.models import LLMSettings
```

Remove these local definitions from `char_lab/config.py`:

```python
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "AGENTS.MD").exists() or (path / "AGENTS.md").exists():
            return path
    return current


def _resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _resolve_llm_paths(project_root: Path, settings: LLMSettings) -> LLMSettings:
    return settings.model_copy(
        update={"prompt_path": _resolve_path(project_root, settings.prompt_path)}
    )


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


def _load_settings_payload(root: Path) -> dict[str, Any]:
    settings_path = root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def merge_llm_settings(
    base: LLMSettings,
    *overrides: LLMSettings | None,
) -> LLMSettings:
    data = base.model_dump()
    for override in overrides:
        if override is None:
            continue
        for key, value in override.model_dump(exclude_none=True).items():
            data[key] = value
    return LLMSettings.model_validate(data)
```

In `labrat_sk/settings.py`, replace imports:

```python
from lab_core.config import find_project_root, merge_llm_settings
from lab_core.models import LLMSettings
```

In `pyrightconfig.json`, add `lab_core` to the `include` array:

```json
{
  "typeCheckingMode": "basic",
  "include": [
    "char_lab",
    "scripts",
    "tests",
    "char_lab_streamlit",
    "toy_math_domain",
    "labrat_sk",
    "labrat_streamlit",
    "lab_core"
  ],
  "exclude": [".venv", ".pytest_cache", ".ruff_cache", "corpora", "runs"],
  "venvPath": ".",
  "venv": ".venv",
  "pythonVersion": "3.13",
  "executionEnvironments": [
    {
      "root": ".",
      "extraPaths": ["."]
    }
  ],
  "reportMissingTypeStubs": false
}
```

In `tests/test_config.py` and `tests/labrat_sk/test_settings.py`, replace:

```python
from char_lab.models import LLMSettings
```

with:

```python
from lab_core.models import LLMSettings
```

- [ ] **Step 5: Run config tests and verify GREEN**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core\test_config.py tests\test_config.py tests\labrat_sk\test_settings.py -q
```

Expected: all selected config/settings tests pass.

- [ ] **Step 6: Run type and lint checks for changed modules**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check lab_core char_lab labrat_sk tests\lab_core tests\test_config.py tests\labrat_sk\test_settings.py
.venv\Scripts\pyright.exe
```

Expected: ruff reports `All checks passed!`; pyright reports `0 errors`.

- [ ] **Step 7: Commit Task 1**

Run:

```powershell
git add lab_core char_lab\models.py char_lab\config.py labrat_sk\settings.py pyrightconfig.json tests\lab_core\test_config.py tests\test_config.py tests\labrat_sk\test_settings.py
git commit -m "feat: extract shared settings models to lab core"
```

Expected: commit succeeds and includes only config/model extraction files and
their tests.

## Task 2: Extract Shared LLM Client And Runtime Logging

**Files:**
- Create: `lab_core/llm/__init__.py`
- Create: `lab_core/llm/client.py`
- Create: `lab_core/runtime_logging.py`
- Modify: `char_lab/llm/client.py`
- Modify: `char_lab/runtime_logging.py`
- Modify: `tests/llm/test_client.py`
- Modify: `tests/test_runtime_logging.py`
- Create: `tests/lab_core/test_runtime_logging.py`

- [ ] **Step 1: Write failing lab-core runtime logging tests**

Create `tests/lab_core/test_runtime_logging.py`:

```python
from __future__ import annotations

import logging
from uuid import UUID

from langchain_core.outputs import LLMResult

from lab_core.runtime_logging import (
    LocalInvocationCallback,
    configure_runtime_logging,
    duration_ms,
    invocation_config,
)


def test_invocation_config_contains_safe_metadata() -> None:
    config = invocation_config(
        phase="test-phase",
        provider="openrouter",
        model="model-a",
        actor_id="actor-a",
        corpus_id="corpus-a",
        session_id="session-a",
    )

    assert config["metadata"] == {
        "phase": "test-phase",
        "provider": "openrouter",
        "model": "model-a",
        "actor_id": "actor-a",
        "corpus_id": "corpus-a",
        "session_id": "session-a",
    }
    assert len(config["callbacks"]) == 1
    assert isinstance(config["callbacks"][0], LocalInvocationCallback)


def test_configure_runtime_logging_sets_named_logger_level() -> None:
    configure_runtime_logging("INFO", logger_names=("lab_core_test_logger",))

    assert logging.getLogger("lab_core_test_logger").level == logging.INFO


async def test_local_invocation_callback_logs_end(caplog) -> None:
    callback = LocalInvocationCallback()
    run_id = UUID("00000000-0000-0000-0000-000000000001")

    with caplog.at_level(logging.INFO, logger="lab_core.runtime_logging"):
        await callback.on_chat_model_start(
            serialized={"name": "test"},
            messages=[],
            run_id=run_id,
            metadata={"phase": "phase-a", "model": "model-a"},
        )
        await callback.on_llm_end(LLMResult(generations=[]), run_id=run_id)

    assert "llm.start phase=phase-a model=model-a" in caplog.text
    assert "llm.end phase=phase-a model=model-a" in caplog.text


def test_duration_ms_returns_integer() -> None:
    assert isinstance(duration_ms(0), int)
```

- [ ] **Step 2: Run runtime logging tests and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core\test_runtime_logging.py -q
```

Expected: failure because `lab_core.runtime_logging` does not exist.

- [ ] **Step 3: Create generic runtime logging implementation**

Create `lab_core/runtime_logging.py`:

```python
from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig


logger = logging.getLogger(__name__)
DEFAULT_LOG_LEVEL = "WARNING"
LOG_LEVEL_CHOICES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_SAFE_METADATA_KEYS = (
    "phase",
    "actor_id",
    "corpus_id",
    "session_id",
    "provider",
    "model",
)


def duration_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVEL_CHOICES,
        default=DEFAULT_LOG_LEVEL,
        help="Console logging level; INFO enables concise runtime lifecycle logs.",
    )


def configure_runtime_logging(
    log_level: str,
    *,
    logger_names: Iterable[str] = (),
) -> None:
    level = getattr(logging, log_level.upper())
    logging.basicConfig(level=level, format="%(levelname)s:%(message)s")
    for logger_name in logger_names:
        logging.getLogger(logger_name).setLevel(level)


def _safe_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    values = metadata or {}
    return {
        key: str(values[key])
        for key in _SAFE_METADATA_KEYS
        if values.get(key) is not None
    }


def _format_fields(fields: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in fields.items())


def _usage_fields(response: LLMResult) -> dict[str, int]:
    output = response.llm_output or {}
    raw_usage = output.get("token_usage")
    if not isinstance(raw_usage, dict):
        return {}
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance((value := raw_usage.get(key)), int)
    }


def invocation_config(
    *,
    phase: str,
    provider: str,
    model: str,
    actor_id: str | None = None,
    corpus_id: str | None = None,
    session_id: str | None = None,
) -> RunnableConfig:
    metadata = _safe_metadata(
        {
            "phase": phase,
            "actor_id": actor_id,
            "corpus_id": corpus_id,
            "session_id": session_id,
            "provider": provider,
            "model": model,
        }
    )
    return {
        "callbacks": [LocalInvocationCallback()],
        "metadata": metadata,
    }


class LocalInvocationCallback(AsyncCallbackHandler):
    def __init__(self) -> None:
        self._active_runs: dict[UUID, tuple[float, dict[str, str]]] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, kwargs
        fields = _safe_metadata(metadata)
        self._active_runs[run_id] = (perf_counter(), fields)
        try:
            logger.info("llm.start %s", _format_fields(fields))
        except Exception:
            return

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            **_usage_fields(response),
        }
        try:
            logger.info("llm.end %s", _format_fields(output_fields))
        except Exception:
            return

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            "error": type(error).__name__,
        }
        try:
            logger.warning("llm.error %s", _format_fields(output_fields))
        except Exception:
            return
```

- [ ] **Step 4: Move LLM client implementation to `lab_core`**

Create `lab_core/llm/__init__.py`:

```python
"""Shared LLM client helpers."""
```

Create `lab_core/llm/client.py` by copying the current content of
`char_lab/llm/client.py`, then make these exact import and type changes:

```python
from typing import Any, Protocol

from lab_core.models import LLMSettings
```

Add this protocol above `_effective_provider`:

```python
class ProviderSettingsLike(Protocol):
    openrouter_api_key: str | None
    openrouter_base_url: str
    ollama_base_url: str
```

Replace all type annotations of `Settings` in `lab_core/llm/client.py` with
`ProviderSettingsLike`.

Remove this import from the copied file:

```python
from char_lab.config import Settings
from char_lab.models import LLMSettings
```

Replace `char_lab/llm/client.py` with this compatibility wrapper:

```python
from __future__ import annotations

from lab_core.llm.client import (
    build_chat_model,
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
    close_cached_async_clients_for_current_loop,
)

__all__ = [
    "build_chat_model",
    "build_chat_ollama_kwargs",
    "build_chat_openai_kwargs",
    "close_cached_async_clients_for_current_loop",
]
```

- [ ] **Step 5: Update Character Lab runtime logging wrapper**

Replace `char_lab/runtime_logging.py` with:

```python
from __future__ import annotations

import logging

from lab_core.runtime_logging import (
    DEFAULT_LOG_LEVEL,
    LOG_LEVEL_CHOICES,
    LocalInvocationCallback,
    add_log_level_argument,
    configure_runtime_logging as configure_named_runtime_logging,
    duration_ms,
    invocation_config,
)

from char_lab.config import Settings


logger = logging.getLogger(__name__)


def configure_runtime_logging(log_level: str) -> None:
    configure_named_runtime_logging(
        log_level,
        logger_names=(
            "char_lab",
            "char_lab_streamlit",
            "char_lab_session_viewer",
        ),
    )


def log_config_ready(settings: Settings) -> None:
    logger.info(
        "config.ready pre_read_provider=openrouter pre_read_model=%s "
        "post_read_provider=openrouter post_read_model=%s "
        "actor_provider=%s actor_model=%s "
        "producer_provider=openrouter producer_model=%s "
        "embedding_model=%s runs_dir=%s openrouter_key_present=%s "
        "actor_rehearsals=%s retrievals=%s ingestions=%s",
        settings.rehearsal_pre_read.model or "none",
        settings.rehearsal_post_read.model or "none",
        settings.actor_turn.provider or "openrouter",
        settings.actor_turn.model or "none",
        settings.producer_agent.model or "none",
        settings.active_embedding_model,
        settings.runs_dir,
        settings.openrouter_api_key is not None,
        settings.max_concurrent_actor_rehearsals,
        settings.max_concurrent_retrievals,
        settings.max_concurrent_ingestions,
    )


__all__ = [
    "DEFAULT_LOG_LEVEL",
    "LOG_LEVEL_CHOICES",
    "LocalInvocationCallback",
    "add_log_level_argument",
    "configure_runtime_logging",
    "duration_ms",
    "invocation_config",
    "log_config_ready",
]
```

- [ ] **Step 6: Update LLM client tests to target `lab_core`**

In `tests/llm/test_client.py`, replace imports:

```python
from char_lab.llm import client as client_module
from char_lab.llm.client import (
```

with:

```python
from lab_core.llm import client as client_module
from lab_core.llm.client import (
```

Replace:

```python
from char_lab.models import LLMSettings
```

with:

```python
from lab_core.models import LLMSettings
```

Keep `from char_lab.config import Settings` because these tests can still use
Character Lab settings as an object satisfying the shared provider protocol.

- [ ] **Step 7: Run LLM and runtime logging tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core\test_runtime_logging.py tests\llm\test_client.py tests\test_runtime_logging.py -q
```

Expected: all selected LLM and runtime logging tests pass.

- [ ] **Step 8: Run lint and type checks for shared runtime files**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check lab_core char_lab\llm char_lab\runtime_logging.py tests\lab_core tests\llm\test_client.py tests\test_runtime_logging.py
.venv\Scripts\pyright.exe
```

Expected: ruff reports `All checks passed!`; pyright reports `0 errors`.

- [ ] **Step 9: Commit Task 2**

Run:

```powershell
git add lab_core\llm lab_core\runtime_logging.py char_lab\llm\client.py char_lab\runtime_logging.py tests\lab_core\test_runtime_logging.py tests\llm\test_client.py tests\test_runtime_logging.py
git commit -m "feat: extract shared llm runtime to lab core"
```

Expected: commit succeeds and includes only LLM/runtime extraction files and
their tests.

## Task 3: Remove Labrat And Toy Math Imports From Character Lab

**Files:**
- Modify: `labrat_sk/planner.py`
- Modify: `labrat_sk/analyser.py`
- Modify: `toy_math_domain/runner.py`
- Modify: `tests/labrat_sk/test_planner.py`
- Modify: `tests/labrat_sk/test_analyser.py`
- Modify: `tests/toy_math_domain/test_runner.py`
- Create: `tests/test_package_boundaries.py`

- [ ] **Step 1: Write package boundary tests**

Create `tests/test_package_boundaries.py`:

```python
from __future__ import annotations

import ast
from pathlib import Path


SOURCE_ROOTS = {
    "lab_core": [
        Path("lab_core"),
        Path("packages/lab-core/src/lab_core"),
    ],
    "labrat_sk": [
        Path("labrat_sk"),
        Path("packages/labrat-sk/src/labrat_sk"),
    ],
    "toy_math_domain": [
        Path("toy_math_domain"),
        Path("packages/toy-math-domain/src/toy_math_domain"),
    ],
}

FORBIDDEN_IMPORTS = {
    "lab_core": ("char_lab", "labrat_sk", "toy_math_domain"),
    "labrat_sk": ("char_lab",),
    "toy_math_domain": ("char_lab", "labrat_sk"),
}


def _existing_roots(package_name: str) -> list[Path]:
    return [path for path in SOURCE_ROOTS[package_name] if path.exists()]


def _imported_module_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_package_sources_do_not_use_forbidden_imports() -> None:
    violations: list[str] = []
    for package_name, forbidden_prefixes in FORBIDDEN_IMPORTS.items():
        roots = _existing_roots(package_name)
        assert roots, f"no source root found for {package_name}"
        for root in roots:
            for path in root.rglob("*.py"):
                for imported_name in _imported_module_names(path):
                    for forbidden_prefix in forbidden_prefixes:
                        if (
                            imported_name == forbidden_prefix
                            or imported_name.startswith(f"{forbidden_prefix}.")
                        ):
                            violations.append(
                                f"{path}: imports {imported_name}, "
                                f"forbidden in {package_name}"
                            )

    assert violations == []
```

- [ ] **Step 2: Run boundary test and verify RED**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py -q
```

Expected: failure showing `labrat_sk` and `toy_math_domain` imports from
`char_lab`.

- [ ] **Step 3: Update Labrat planner/analyser to provider settings**

In `labrat_sk/planner.py`, replace:

```python
from char_lab.config import Settings as CharLabSettings
from char_lab.config import load_settings as load_char_lab_settings
from char_lab.llm.client import build_chat_model
```

with:

```python
from lab_core.config import ProviderSettings, load_provider_settings
from lab_core.llm.client import build_chat_model
```

Update `build_planner_client` signature:

```python
def build_planner_client(
    *,
    labrat_settings: LabratSettings | None = None,
    provider_settings: ProviderSettings | None = None,
) -> PlannerClient:
```

Replace:

```python
    resolved_char_lab_settings = char_lab_settings or load_char_lab_settings(
        resolved_labrat_settings.project_root
    )
```

with:

```python
    resolved_provider_settings = provider_settings or load_provider_settings(
        resolved_labrat_settings.project_root
    )
```

Replace the `build_chat_model` call argument:

```python
        settings=resolved_provider_settings,
```

In `labrat_sk/analyser.py`, replace:

```python
from char_lab.config import Settings as CharLabSettings
from char_lab.config import load_settings as load_char_lab_settings
from char_lab.llm.client import build_chat_model
```

with:

```python
from lab_core.config import ProviderSettings, load_provider_settings
from lab_core.llm.client import build_chat_model
```

Update `generate_analyser_report` signature:

```python
def generate_analyser_report(
    session: LabratSessionState,
    *,
    labrat_settings: LabratSettings | None = None,
    provider_settings: ProviderSettings | None = None,
    chat_model: Any = None,
) -> ReportResult:
```

Replace the chat build line:

```python
        chat = chat_model or _build_chat(settings, provider_settings)
```

Update `_build_chat`:

```python
def _build_chat(
    labrat_settings: LabratSettings,
    provider_settings: ProviderSettings | None,
) -> Any:
    resolved_provider_settings = provider_settings or load_provider_settings(
        labrat_settings.project_root
    )
    configure_langsmith_environment(labrat_settings)
    return build_chat_model(
        settings=resolved_provider_settings,
        llm_settings=labrat_settings.analyser_llm,
    )
```

- [ ] **Step 4: Update toy math runner to provider settings**

In `toy_math_domain/runner.py`, replace:

```python
from char_lab.config import load_settings
from char_lab.llm.client import build_chat_model
from char_lab.models import LLMSettings
from char_lab.runtime_logging import duration_ms, invocation_config
```

with:

```python
from lab_core.config import load_provider_settings
from lab_core.llm.client import build_chat_model
from lab_core.models import LLMSettings
from lab_core.runtime_logging import duration_ms, invocation_config
```

Replace:

```python
    settings = load_settings()
```

with:

```python
    settings = load_provider_settings()
```

- [ ] **Step 5: Update Labrat and toy math tests**

In `tests/labrat_sk/test_planner.py`, replace:

```python
from char_lab.config import Settings
from char_lab.models import LLMSettings
```

with:

```python
from lab_core.config import ProviderSettings
from lab_core.models import LLMSettings
```

Update fake chat builder annotations in that file:

```python
def fake_build_chat_model(
    *,
    settings: ProviderSettings,
    llm_settings: LLMSettings,
) -> FakeChat:
```

Replace any `Settings(project_root=tmp_path, ...)` values that are passed into
`build_planner_client` with:

```python
ProviderSettings(
    project_root=tmp_path,
    openrouter_api_key="test-key",
    openrouter_base_url="https://openrouter.example.invalid/v1",
    ollama_base_url="http://ollama.example.invalid:11434",
)
```

Pass that value as `provider_settings=provider_settings`.

In `tests/labrat_sk/test_analyser.py`, replace fake settings imports and
arguments the same way:

```python
from lab_core.config import ProviderSettings
from lab_core.models import LLMSettings
```

In `tests/toy_math_domain/test_runner.py`, replace:

```python
from char_lab.config import Settings
from char_lab.models import LLMSettings
```

with:

```python
from lab_core.config import ProviderSettings
from lab_core.models import LLMSettings
```

Update `_settings`:

```python
def _settings(tmp_path: Path) -> ProviderSettings:
    return ProviderSettings(
        project_root=tmp_path,
        openrouter_api_key="test-key",
        openrouter_base_url="https://openrouter.example.invalid/v1",
        ollama_base_url="http://ollama.example.invalid:11434",
    )
```

Replace monkeypatch targets:

```python
"toy_math_domain.runner.load_settings"
```

with:

```python
"toy_math_domain.runner.load_provider_settings"
```

- [ ] **Step 6: Run boundary and focused Labrat/toy math tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py tests\labrat_sk tests\toy_math_domain -q
```

Expected: all selected tests pass, including the boundary test.

- [ ] **Step 7: Run import search**

Run:

```powershell
rg -n "from char_lab|import char_lab" labrat_sk toy_math_domain lab_core
```

Expected: no output.

- [ ] **Step 8: Run lint and type checks**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check lab_core labrat_sk toy_math_domain tests\test_package_boundaries.py tests\labrat_sk tests\toy_math_domain
.venv\Scripts\pyright.exe
```

Expected: ruff reports `All checks passed!`; pyright reports `0 errors`.

- [ ] **Step 9: Commit Task 3**

Run:

```powershell
git add labrat_sk\planner.py labrat_sk\analyser.py toy_math_domain\runner.py tests\labrat_sk\test_planner.py tests\labrat_sk\test_analyser.py tests\toy_math_domain\test_runner.py tests\test_package_boundaries.py
git commit -m "feat: decouple labrat and toy math from char lab"
```

Expected: commit succeeds and includes only Labrat/toy math decoupling files
and boundary tests.

## Task 4: Add Package Metadata And Documentation

**Files:**
- Create: `packages/lab-core/pyproject.toml`
- Create: `packages/lab-core/README.md`
- Create: `packages/labrat-sk/pyproject.toml`
- Create: `packages/labrat-sk/README.md`
- Create: `packages/toy-math-domain/pyproject.toml`
- Create: `packages/toy-math-domain/README.md`
- Create: `packages/char-lab/pyproject.toml`
- Create: `packages/char-lab/README.md`
- Modify: `README.md`

- [ ] **Step 1: Create package metadata files**

Create `packages/lab-core/pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "lab-core"
version = "0.1.0"
description = "Shared provider, LLM, config, and runtime helpers for the Lab workspace."
requires-python = ">=3.13"
dependencies = [
    "httpx",
    "langchain-core",
    "langchain-openai",
    "pydantic>=2",
    "python-dotenv",
]

[tool.setuptools]
package-dir = {"" = "../../"}

[tool.setuptools.packages.find]
where = ["../../"]
include = ["lab_core*"]
```

Create `packages/toy-math-domain/pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "toy-math-domain"
version = "0.1.0"
description = "Toy arithmetic domain for Labrat experiments."
requires-python = ">=3.13"
dependencies = [
    "lab-core",
    "langchain-core",
    "langgraph",
    "pydantic>=2",
]

[tool.setuptools]
package-dir = {"" = "../../"}

[tool.setuptools.packages.find]
where = ["../../"]
include = ["toy_math_domain*"]
```

Create `packages/labrat-sk/pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "labrat-sk"
version = "0.1.0"
description = "Labrat experiment planner, checker, runner, analyser, and Streamlit shell."
requires-python = ">=3.13"
dependencies = [
    "lab-core",
    "toy-math-domain",
    "langchain-core",
    "langgraph",
    "pydantic>=2",
    "streamlit",
    "streamlit-code-editor",
]

[tool.setuptools]
package-dir = {"" = "../../"}

[tool.setuptools.packages.find]
where = ["../../"]
include = ["labrat_sk*", "labrat_streamlit*"]
```

Create `packages/char-lab/pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "char-lab"
version = "0.1.0"
description = "Character Lab rehearsal, corpus, session, and Streamlit packages."
requires-python = ">=3.13"
dependencies = [
    "lab-core",
    "chromadb",
    "langchain",
    "langchain-chroma",
    "langchain-community",
    "langchain-core",
    "langchain-openai",
    "langchain-text-splitters",
    "langgraph",
    "pydantic>=2",
    "streamlit",
    "streamlit-code-editor",
]

[tool.setuptools]
package-dir = {"" = "../../"}

[tool.setuptools.packages.find]
where = ["../../"]
include = ["char_lab*", "char_lab_streamlit*", "char_lab_session_viewer*"]
```

- [ ] **Step 2: Create package README files**

Create `packages/lab-core/README.md`:

````markdown
# lab-core

Shared infrastructure for the Lab workspace packages.

## Owns

- `lab_core.models.LLMSettings`
- `lab_core.config.ProviderSettings`
- provider defaults and project-root discovery
- shared LLM settings merge/path helpers
- `lab_core.llm.client.build_chat_model`
- generic runtime invocation logging helpers

## Must Not Import

- `char_lab`
- `labrat_sk`
- `toy_math_domain`

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core tests\llm\test_client.py -q
.venv\Scripts\python.exe -m ruff check lab_core tests\lab_core tests\llm\test_client.py
```
````

Create `packages/toy-math-domain/README.md`:

````markdown
# toy-math-domain

Toy arithmetic domain used as Labrat's default/demo domain.

## Owns

- arithmetic task and presentation models
- arithmetic prompt builder
- model runner
- evaluator functions
- `LABRAT_MODELS`
- `LABRAT_FUNCTIONS`
- `LABRAT_DOMAIN_DESCRIPTION`

## Depends On

- `lab_core`

## Must Not Import

- `char_lab`
- `labrat_sk`

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\toy_math_domain -q
.venv\Scripts\python.exe -m ruff check toy_math_domain tests\toy_math_domain
```
````

Create `packages/labrat-sk/README.md`:

````markdown
# labrat-sk

Labrat experiment planner, manifest runtime, script checker, script runner,
analyser, workflow, and Streamlit shell.

## Owns

- domain runtime contracts
- manifest generation and overlays
- planner client and graph
- planner tools
- script checker and runner
- analyser/report flow
- `labrat_streamlit`

## Depends On

- `lab_core`
- `toy_math_domain` for the default/demo domain loader

## Must Not Import

- `char_lab`

## Streamlit

Current direct command after source moves:

```powershell
.\.venv\Scripts\streamlit.exe run packages\labrat-sk\src\labrat_streamlit\app.py
```

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
.venv\Scripts\python.exe -m ruff check labrat_sk labrat_streamlit tests\labrat_sk tests\labrat_streamlit
```
````

Create `packages/char-lab/README.md` by moving the current Character Lab content
from root `README.md` into this file, then add this package header above the
existing `# Character Lab` heading:

````markdown
# char-lab Package

Character Lab owns corpus, rehearsal, take, session, ProducerAgent, Streamlit,
and session-viewer behavior.

This package depends on `lab_core` for shared LLM provider dispatch, generic LLM
settings, and invocation logging.

````

- [ ] **Step 3: Replace root README with monorepo overview**

Replace root `README.md` with:

````markdown
# Lab Workspace

This repository is a monorepo for related local LLM experimentation packages.

## Packages

- `packages/lab-core/` contains shared provider, LLM, config, and runtime
  helpers.
- `packages/char-lab/` contains Character Lab corpus, rehearsal, take, session,
  Streamlit, and session-viewer code.
- `packages/toy-math-domain/` contains the toy arithmetic domain used by
  Labrat's default/demo workflow.
- `packages/labrat-sk/` contains Labrat planner, manifest, checker, runner,
  analyser, workflow, and Streamlit shell code.

## Setup

Create and activate a local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

After package roots are active, install workspace packages in editable mode:

```powershell
.\.venv\Scripts\python.exe -m pip install -e packages\lab-core
.\.venv\Scripts\python.exe -m pip install -e packages\toy-math-domain
.\.venv\Scripts\python.exe -m pip install -e packages\labrat-sk
.\.venv\Scripts\python.exe -m pip install -e packages\char-lab
```

## Streamlit Apps

Run Labrat:

```powershell
.\.venv\Scripts\streamlit.exe run packages\labrat-sk\src\labrat_streamlit\app.py
```

Run Character Lab:

```powershell
.\.venv\Scripts\streamlit.exe run packages\char-lab\src\char_lab_streamlit\app.py
```

Run the Character Lab session viewer:

```powershell
.\.venv\Scripts\streamlit.exe run packages\char-lab\src\char_lab_session_viewer\app.py
```

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\pyright.exe
git diff --check
```

## Documentation

- `docs/superpowers/specs/` contains dated design records.
- `docs/superpowers/plans/` contains dated implementation plans.
- `docs/char_lab/` contains Character Lab architecture diagrams and audit docs.
- `docs/labrat/` contains Labrat architecture and UI docs.

Historical superpowers docs are not moved during the package split.
````

- [ ] **Step 4: Run package metadata and docs checks**

Run:

```powershell
.venv\Scripts\python.exe -m pip install -e packages\lab-core --no-deps
.venv\Scripts\python.exe -m pip install -e packages\toy-math-domain --no-deps
.venv\Scripts\python.exe -m pip install -e packages\labrat-sk --no-deps
.venv\Scripts\python.exe -m pip install -e packages\char-lab --no-deps
git diff --check
```

Expected: each editable install completes successfully; `git diff --check`
prints no output.

- [ ] **Step 5: Run focused docs path search**

Run:

```powershell
rg -n "streamlit.exe run (char_lab_streamlit|labrat_streamlit|char_lab_session_viewer)" README.md packages docs
```

Expected: no output from root `README.md` or package READMEs. Historical files
under `docs/superpowers` may appear; leave those unchanged.

- [ ] **Step 6: Commit Task 4**

Run:

```powershell
git add README.md packages\lab-core packages\toy-math-domain packages\labrat-sk packages\char-lab
git commit -m "docs: add monorepo package metadata and readmes"
```

Expected: commit succeeds and includes package metadata plus README files.

## Task 5: Move Source Trees Into Package Roots

**Files:**
- Move: `lab_core/` to `packages/lab-core/src/lab_core/`
- Move: `toy_math_domain/` to `packages/toy-math-domain/src/toy_math_domain/`
- Move: `labrat_sk/` to `packages/labrat-sk/src/labrat_sk/`
- Move: `labrat_streamlit/` to `packages/labrat-sk/src/labrat_streamlit/`
- Move: `char_lab/` to `packages/char-lab/src/char_lab/`
- Move: `char_lab_streamlit/` to `packages/char-lab/src/char_lab_streamlit/`
- Move: `char_lab_session_viewer/` to `packages/char-lab/src/char_lab_session_viewer/`
- Modify: `pytest.ini`
- Modify: `pyrightconfig.json`
- Modify: `ruff.toml`
- Modify: `tests/test_package_boundaries.py`

- [ ] **Step 1: Move source directories with git**

Run:

```powershell
New-Item -ItemType Directory -Force packages\lab-core\src | Out-Null
New-Item -ItemType Directory -Force packages\toy-math-domain\src | Out-Null
New-Item -ItemType Directory -Force packages\labrat-sk\src | Out-Null
New-Item -ItemType Directory -Force packages\char-lab\src | Out-Null
git mv lab_core packages\lab-core\src\lab_core
git mv toy_math_domain packages\toy-math-domain\src\toy_math_domain
git mv labrat_sk packages\labrat-sk\src\labrat_sk
git mv labrat_streamlit packages\labrat-sk\src\labrat_streamlit
git mv char_lab packages\char-lab\src\char_lab
git mv char_lab_streamlit packages\char-lab\src\char_lab_streamlit
git mv char_lab_session_viewer packages\char-lab\src\char_lab_session_viewer
```

Expected: source directories are moved under `packages/*/src`.

- [ ] **Step 2: Update package metadata for `src` layout**

In `packages/lab-core/pyproject.toml`, replace:

```toml
[tool.setuptools]
package-dir = {"" = "../../"}

[tool.setuptools.packages.find]
where = ["../../"]
include = ["lab_core*"]
```

with:

```toml
[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["lab_core*"]
```

Make the same `package-dir` and `where` replacement in:

- `packages/toy-math-domain/pyproject.toml`
- `packages/labrat-sk/pyproject.toml`
- `packages/char-lab/pyproject.toml`

Keep each package's existing `include` list.

- [ ] **Step 3: Update pytest configuration**

Replace `pytest.ini` with:

```ini
[pytest]
pythonpath =
    .
    packages/lab-core/src
    packages/toy-math-domain/src
    packages/labrat-sk/src
    packages/char-lab/src
addopts = --import-mode=importlib
```

- [ ] **Step 4: Update pyright configuration**

Replace `pyrightconfig.json` with:

```json
{
  "typeCheckingMode": "basic",
  "include": [
    "packages/lab-core/src",
    "packages/toy-math-domain/src",
    "packages/labrat-sk/src",
    "packages/char-lab/src",
    "scripts",
    "tests"
  ],
  "exclude": [".venv", ".pytest_cache", ".ruff_cache", "corpora", "runs"],
  "venvPath": ".",
  "venv": ".venv",
  "pythonVersion": "3.13",
  "executionEnvironments": [
    {
      "root": ".",
      "extraPaths": [
        ".",
        "packages/lab-core/src",
        "packages/toy-math-domain/src",
        "packages/labrat-sk/src",
        "packages/char-lab/src"
      ]
    }
  ],
  "reportMissingTypeStubs": false
}
```

- [ ] **Step 5: Update ruff path ignores**

Replace `ruff.toml` with:

```toml
[lint.per-file-ignores]
"scripts/*.py" = ["E402"]
"packages/char-lab/src/char_lab_streamlit/app.py" = ["E402"]
"packages/char-lab/src/char_lab_session_viewer/app.py" = ["E402"]
"packages/labrat-sk/src/labrat_streamlit/app.py" = ["E402"]
```

- [ ] **Step 6: Update source-path references in tests**

Run:

```powershell
rg -n "char_lab_streamlit/app.py|char_lab_session_viewer/app.py|labrat_streamlit/app.py|char_lab/|labrat_sk/|toy_math_domain/|lab_core/" tests README.md packages docs
```

For current docs and tests, update source paths to `packages/*/src/...`.
Leave dated historical path references under `docs/superpowers` unchanged.

In `tests/test_package_boundaries.py`, leave `SOURCE_ROOTS` as written in Task
3 because it already supports both pre-move and post-move paths.

- [ ] **Step 7: Reinstall packages in editable mode**

Run:

```powershell
.venv\Scripts\python.exe -m pip install -e packages\lab-core --no-deps
.venv\Scripts\python.exe -m pip install -e packages\toy-math-domain --no-deps
.venv\Scripts\python.exe -m pip install -e packages\labrat-sk --no-deps
.venv\Scripts\python.exe -m pip install -e packages\char-lab --no-deps
```

Expected: each editable install completes successfully.

- [ ] **Step 8: Run package move verification**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py tests\lab_core tests\llm tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain -q
.venv\Scripts\python.exe -m ruff check packages tests\test_package_boundaries.py tests\lab_core tests\llm tests\labrat_sk tests\labrat_streamlit tests\toy_math_domain
.venv\Scripts\pyright.exe
git diff --check
```

Expected: selected tests pass; ruff reports `All checks passed!`; pyright
reports `0 errors`; whitespace check prints no output.

- [ ] **Step 9: Commit Task 5**

Run:

```powershell
git add packages pytest.ini pyrightconfig.json ruff.toml tests README.md
git commit -m "refactor: move source packages into monorepo layout"
```

Expected: commit succeeds and includes source moves plus configuration updates.

## Task 6: Final Boundary Tightening And Workspace Verification

**Files:**
- Modify only files needed to fix verification failures from the package split.

- [ ] **Step 1: Run forbidden import searches**

Run:

```powershell
rg -n "from char_lab|import char_lab" packages\labrat-sk\src packages\toy-math-domain\src packages\lab-core\src
rg -n "from labrat_sk|import labrat_sk" packages\toy-math-domain\src packages\lab-core\src
rg -n "from toy_math_domain|import toy_math_domain" packages\lab-core\src
```

Expected: no output.

- [ ] **Step 2: Run full tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 3: Run full lint**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected: `All checks passed!`

- [ ] **Step 4: Run full type check**

Run:

```powershell
.venv\Scripts\pyright.exe
```

Expected: `0 errors, 0 warnings, 0 informations`.

- [ ] **Step 5: Run whitespace diff check**

Run:

```powershell
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 6: Confirm Streamlit entry paths are documented**

Run:

```powershell
Select-String -Path README.md,packages\labrat-sk\README.md,packages\char-lab\README.md -Pattern "packages\\labrat-sk\\src\\labrat_streamlit\\app.py|packages\\char-lab\\src\\char_lab_streamlit\\app.py|packages\\char-lab\\src\\char_lab_session_viewer\\app.py"
```

Expected: output includes the Labrat, Character Lab, and session viewer
Streamlit commands.

- [ ] **Step 7: Commit final verification fixes**

If any files changed during Task 6, run:

```powershell
git add packages tests README.md pytest.ini pyrightconfig.json ruff.toml
git commit -m "fix: verify monorepo package split"
```

Expected: commit succeeds when verification fixes were required. If no files
changed during Task 6, skip this commit.

## Review Checkpoint

After implementation, review:

- `packages/lab-core/src/lab_core`
- `packages/labrat-sk/src/labrat_sk`
- `packages/labrat-sk/src/labrat_streamlit`
- `packages/toy-math-domain/src/toy_math_domain`
- `packages/char-lab/src/char_lab`
- `packages/char-lab/src/char_lab_streamlit`
- `packages/char-lab/src/char_lab_session_viewer`
- root `README.md`
- package README files
- `tests/test_package_boundaries.py`
- `pyrightconfig.json`, `pytest.ini`, and `ruff.toml`

The key acceptance checks are:

- Labrat source does not import `char_lab`.
- Toy math source does not import `char_lab` or `labrat_sk`.
- `lab_core` source does not import app or domain packages.
- Full tests, lint, type check, and whitespace checks pass.
