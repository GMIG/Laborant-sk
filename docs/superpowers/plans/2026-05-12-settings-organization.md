# Settings Organization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move non-secret RAG Lab defaults into `settings.json`, replace loose actor LLM fields with `LLMSettings`, and support explicit LLM overrides for rehearsal, actor turns, and per-actor take generation.

**Architecture:** Keep one shared `LLMSettings` Pydantic model in `models.py`, load JSON defaults in `config.py`, and merge runtime overrides field-by-field at the service boundary. Services resolve the effective LLM settings immediately before each LangChain call, while scripts preserve their CLI surface by translating flags into `LLMSettings` overrides and logging the resolved settings.

**Tech Stack:** Python, Pydantic v2, LangChain `ChatOpenAI`, pytest, ruff, pyright.

---

## File Structure

- Create: `settings.json`
  - Tracked non-secret defaults for paths, provider base URL, embeddings, LLM phases, and rehearsal retrieval settings.
- Modify: `.env.example`
  - Keep only `OPENROUTER_API_KEY` and the supported local override `OPENROUTER_BASE_URL`.
- Modify: `storylab/rag_lab/models.py`
  - Add `LLMSettings`; replace `ActorConfig.model_name`, `ActorConfig.temperature`, and `ActorConfig.current_prompt_id` with `ActorConfig.llm_settings`; remove `DirectorConfig.current_prompt_id`.
- Modify: `storylab/rag_lab/config.py`
  - Load `settings.json`; resolve relative paths; add `merge_llm_settings`; keep `.env` for API key; expose compatibility `rag_runs_dir` for existing retrieval smoke flows.
- Modify: `storylab/rag_lab/rehearsal.py`
  - Resolve pre-read and post-read LLM settings per call; read prompt files from effective `prompt_path`; pass `reasoning` to `ChatOpenAI` only when present.
- Modify: `storylab/rag_lab/actor_service.py`
  - Resolve actor-turn LLM settings from defaults, `actor.llm_settings`, and explicit override.
- Modify: `storylab/rag_lab/take_manager.py`
  - Accept `actor_llm_settings: dict[str, LLMSettings] | None` and pass the active actor's override into `ActorService.generate_turn`.
- Modify: `scripts/run_pre_read.py`, `scripts/run_post_read.py`, `scripts/run_rehearsal_instruction.py`, `scripts/run_actor_turn.py`, `scripts/run_take.py`, `scripts/run_preset_rehearsal_and_take.py`, `scripts/run_rag_lab.py`, `scripts/run_retrieval.py`
  - Replace old flat settings access with resolved `LLMSettings`; preserve current user-facing flags including `--model-name`, `--temperature`, `--top-k`, and `--log-dir`.
- Modify: `preset/sample_rehearsal_and_take.json`
  - Keep current shape valid; actor-level `llm_settings` may be absent.
- Modify: `README.md`
  - Document `settings.json` for non-secret defaults and `.env` for API key.
- Modify: `docs/uml-class-sessions-op.mmd`
  - Remove `current_prompt_id` from actor/director classes to match code.
- Tests:
  - Modify existing focused tests and create `tests/test_config.py` if it does not exist.

---

### Task 1: JSON Settings Loader And LLMSettings Model

**Files:**
- Create: `settings.json`
- Create: `tests/test_config.py`
- Modify: `storylab/rag_lab/models.py`
- Modify: `storylab/rag_lab/config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py` with these tests:

```python
from __future__ import annotations

import json
from pathlib import Path

from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.models import LLMSettings


def test_load_settings_reads_json_defaults_and_env_key(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "paths": {
                    "corpora_dir": "story-corpora",
                    "runs_dir": "story-runs",
                },
                "provider": {
                    "openrouter_base_url": "https://example.invalid/v1",
                },
                "embeddings": {
                    "model": "embed-model",
                    "fallback_model": "fallback-model",
                },
                "llm": {
                    "rehearsal_pre_read": {
                        "model": "pre-model",
                        "temperature": 0,
                        "max_tokens": 111,
                        "prompt_path": "prompts/pre.md",
                        "reasoning": {"effort": "low"},
                    },
                    "rehearsal_post_read": {
                        "model": "post-model",
                        "temperature": 0.25,
                        "max_tokens": 222,
                        "prompt_path": "prompts/post.md",
                        "reasoning": None,
                    },
                    "actor_turn": {
                        "model": "actor-model",
                        "temperature": 0.7,
                        "max_tokens": 333,
                        "prompt_path": "prompts/actor.md",
                        "reasoning": {"effort": "medium"},
                    },
                },
                "rehearsal": {
                    "pre_read_query_count": 4,
                    "retrieval_top_k": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")

    settings = load_settings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.corpora_dir == tmp_path / "story-corpora"
    assert settings.runs_dir == tmp_path / "story-runs"
    assert settings.openrouter_api_key == "secret-key"
    assert settings.openrouter_base_url == "https://example.invalid/v1"
    assert settings.embedding_model == "embed-model"
    assert settings.fallback_embedding_model == "fallback-model"
    assert settings.rehearsal_pre_read == LLMSettings(
        model="pre-model",
        temperature=0,
        max_tokens=111,
        prompt_path=tmp_path / "prompts" / "pre.md",
        reasoning={"effort": "low"},
    )
    assert settings.rehearsal_post_read.prompt_path == (
        tmp_path / "prompts" / "post.md"
    )
    assert settings.actor_turn.prompt_path == tmp_path / "prompts" / "actor.md"
    assert settings.rehearsal_pre_read_query_count == 4
    assert settings.rehearsal_retrieval_top_k == 5


def test_load_settings_uses_safe_defaults_without_settings_json(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    settings = load_settings(project_root=tmp_path)

    assert settings.openrouter_api_key is None
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.corpora_dir == tmp_path / "corpora"
    assert settings.runs_dir == tmp_path / "runs"
    assert settings.rag_runs_dir == tmp_path / "runs" / "rag_lab"
    assert settings.rehearsal_pre_read.prompt_path == (
        tmp_path / "prompts" / "rehearsal_pre_read_query.md"
    )
    assert settings.rehearsal_post_read.prompt_path == (
        tmp_path / "prompts" / "rehearsal_post_read_json.md"
    )
    assert settings.actor_turn.prompt_path == (
        tmp_path / "prompts" / "take_actor_prompt.md"
    )
    assert settings.rehearsal_pre_read.max_tokens == 800
    assert settings.rehearsal_post_read.temperature == 0.2
    assert settings.actor_turn.temperature == 0.2


def test_openrouter_base_url_env_overrides_json(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": {
                    "openrouter_base_url": "https://json.example/v1",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://env.example/v1")

    settings = load_settings(project_root=tmp_path)

    assert settings.openrouter_base_url == "https://env.example/v1"


def test_merge_llm_settings_applies_partial_overrides_field_by_field(
    tmp_path: Path,
) -> None:
    base = LLMSettings(
        model="base-model",
        temperature=0.2,
        max_tokens=800,
        prompt_path=tmp_path / "base.md",
        reasoning={"effort": "low"},
    )
    actor_override = LLMSettings(temperature=0.5)
    call_override = LLMSettings(
        model="call-model",
        prompt_path=tmp_path / "call.md",
    )

    merged = merge_llm_settings(base, actor_override, call_override)

    assert merged == LLMSettings(
        model="call-model",
        temperature=0.5,
        max_tokens=800,
        prompt_path=tmp_path / "call.md",
        reasoning={"effort": "low"},
    )


def test_settings_constructor_resolves_relative_paths(tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=Path("local-corpora"),
        runs_dir=Path("local-runs"),
        rehearsal_pre_read=LLMSettings(prompt_path=Path("prompts/pre.md")),
        rehearsal_post_read=LLMSettings(prompt_path=Path("prompts/post.md")),
        actor_turn=LLMSettings(prompt_path=Path("prompts/actor.md")),
    )

    assert settings.corpora_dir == tmp_path / "local-corpora"
    assert settings.runs_dir == tmp_path / "local-runs"
    assert settings.rehearsal_pre_read.prompt_path == tmp_path / "prompts" / "pre.md"
    assert settings.rehearsal_post_read.prompt_path == tmp_path / "prompts" / "post.md"
    assert settings.actor_turn.prompt_path == tmp_path / "prompts" / "actor.md"
```

- [ ] **Step 2: Run config tests and verify failure**

Run:

```powershell
pytest tests/test_config.py -q
```

Expected: tests fail because `LLMSettings`, `runs_dir`, `settings.json` loading, and `merge_llm_settings` do not exist yet.

- [ ] **Step 3: Add `LLMSettings` and update actor/director model fields**

In `storylab/rag_lab/models.py`, add imports and model changes:

```python
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMSettings(BaseModel):
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_path: Path | None = None
    reasoning: dict[str, Any] | None = None
```

Replace `ActorConfig` and `DirectorConfig` with:

```python
class ActorConfig(BaseModel):
    actor_id: str
    character_name: str
    based_on_character: str
    source_corpus_id: str
    llm_settings: LLMSettings | None = None


class DirectorConfig(BaseModel):
    director_id: str = "director"
    model_name: str | None = None
    temperature: float | None = None
```

- [ ] **Step 4: Replace settings loading implementation**

In `storylab/rag_lab/config.py`, replace the current settings model and loader with:

```python
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from storylab.rag_lab.models import LLMSettings

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed.
    load_dotenv = None


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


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


def _llm_settings(
    llm_section: dict[str, Any],
    phase_name: str,
    default: LLMSettings,
) -> LLMSettings:
    value = llm_section.get(phase_name, {})
    if not isinstance(value, dict):
        raise ValueError(f"settings.json llm.{phase_name} must be an object")
    return merge_llm_settings(default, LLMSettings.model_validate(value))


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


class Settings(BaseModel):
    project_root: Path = Field(default_factory=find_project_root)
    corpora_dir: Path = Path("corpora")
    runs_dir: Path = Path("runs")
    openrouter_api_key: str | None = None
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    embedding_model: str | None = None
    fallback_embedding_model: str = "deterministic-hash-v1"
    rehearsal_pre_read: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0,
            max_tokens=800,
            prompt_path=Path("prompts") / "rehearsal_pre_read_query.md",
        )
    )
    rehearsal_post_read: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("prompts") / "rehearsal_post_read_json.md",
        )
    )
    actor_turn: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("prompts") / "take_actor_prompt.md",
        )
    )
    rehearsal_pre_read_query_count: int = Field(default=3, ge=1, le=12)
    rehearsal_retrieval_top_k: int = Field(default=3, ge=1)

    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()
        resolved_corpora = _resolve_path(self.project_root, self.corpora_dir)
        resolved_runs = _resolve_path(self.project_root, self.runs_dir)
        if resolved_corpora is not None:
            self.corpora_dir = resolved_corpora
        if resolved_runs is not None:
            self.runs_dir = resolved_runs
        self.rehearsal_pre_read = _resolve_llm_paths(
            self.project_root, self.rehearsal_pre_read
        )
        self.rehearsal_post_read = _resolve_llm_paths(
            self.project_root, self.rehearsal_post_read
        )
        self.actor_turn = _resolve_llm_paths(self.project_root, self.actor_turn)

    @property
    def rag_runs_dir(self) -> Path:
        return self.runs_dir / "rag_lab"

    @property
    def has_rehearsal_pre_read_query_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_pre_read.model)

    @property
    def has_rehearsal_post_read_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_post_read.model)

    @property
    def has_chat_model(self) -> bool:
        return bool(self.openrouter_api_key and self.actor_turn.model)

    @property
    def has_remote_embedding_model(self) -> bool:
        return bool(self.openrouter_api_key and self.embedding_model)

    @property
    def active_embedding_model(self) -> str:
        return self.embedding_model or self.fallback_embedding_model


def load_settings(project_root: Path | None = None) -> Settings:
    root = (project_root or find_project_root()).resolve()
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)

    payload = _load_settings_payload(root)
    paths = _section(payload, "paths")
    provider = _section(payload, "provider")
    embeddings = _section(payload, "embeddings")
    llm = _section(payload, "llm")
    rehearsal = _section(payload, "rehearsal")

    defaults = Settings(project_root=root)

    return Settings(
        project_root=root,
        corpora_dir=Path(paths.get("corpora_dir", defaults.corpora_dir)),
        runs_dir=Path(paths.get("runs_dir", defaults.runs_dir)),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=(
            os.getenv("OPENROUTER_BASE_URL")
            or provider.get("openrouter_base_url")
            or DEFAULT_OPENROUTER_BASE_URL
        ),
        embedding_model=embeddings.get("model"),
        fallback_embedding_model=(
            embeddings.get("fallback_model") or defaults.fallback_embedding_model
        ),
        rehearsal_pre_read=_llm_settings(
            llm, "rehearsal_pre_read", defaults.rehearsal_pre_read
        ),
        rehearsal_post_read=_llm_settings(
            llm, "rehearsal_post_read", defaults.rehearsal_post_read
        ),
        actor_turn=_llm_settings(llm, "actor_turn", defaults.actor_turn),
        rehearsal_pre_read_query_count=(
            rehearsal.get("pre_read_query_count")
            or defaults.rehearsal_pre_read_query_count
        ),
        rehearsal_retrieval_top_k=(
            rehearsal.get("retrieval_top_k") or defaults.rehearsal_retrieval_top_k
        ),
    )
```

- [ ] **Step 5: Add tracked `settings.json` defaults**

Create `settings.json`:

```json
{
  "paths": {
    "corpora_dir": "corpora",
    "runs_dir": "runs"
  },
  "provider": {
    "openrouter_base_url": "https://openrouter.ai/api/v1"
  },
  "embeddings": {
    "model": null,
    "fallback_model": "deterministic-hash-v1"
  },
  "llm": {
    "rehearsal_pre_read": {
      "model": null,
      "temperature": 0,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_pre_read_query.md",
      "reasoning": null
    },
    "rehearsal_post_read": {
      "model": null,
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_post_read_json.md",
      "reasoning": null
    },
    "actor_turn": {
      "model": null,
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    }
  },
  "rehearsal": {
    "pre_read_query_count": 3,
    "retrieval_top_k": 3
  }
}
```

- [ ] **Step 6: Run config tests and verify pass**

Run:

```powershell
pytest tests/test_config.py -q
```

Expected: all config tests pass.

- [ ] **Step 7: Commit Task 1**

Run:

```powershell
git add settings.json tests/test_config.py storylab/rag_lab/models.py storylab/rag_lab/config.py
git commit -m "Add JSON-backed LLM settings"
```

Expected: commit succeeds with only Task 1 files staged.

---

### Task 2: RehearsalService Runtime LLM Resolution

**Files:**
- Modify: `tests/test_rehearsal.py`
- Modify: `storylab/rag_lab/rehearsal.py`

- [ ] **Step 1: Add failing rehearsal LLM settings tests**

In `tests/test_rehearsal.py`, update existing settings helpers to construct settings with `LLMSettings`, and add these tests near the existing pre-read/post-read LLM tests:

```python
from storylab.rag_lab.models import LLMSettings
```

```python
def test_pre_read_uses_effective_llm_settings_and_reasoning(
    tmp_path, monkeypatch
):
    prompt_path = tmp_path / "prompts" / "pre_override.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("OVERRIDE PRE PROMPT", encoding="utf-8")
    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def invoke(self, messages):
            captured["messages"] = messages

            class Response:
                content = (
                    '{"queries": ['
                    '{"selected_category": "voice", '
                    '"why_this_category": "needed", '
                    '"query": "Olenka voice pressure"}'
                    "]}"
                )

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChat)
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        rehearsal_pre_read=LLMSettings(
            model="default-pre-model",
            temperature=0,
            max_tokens=100,
            prompt_path=tmp_path / "prompts" / "pre_default.md",
        ),
        rehearsal_pre_read_query_count=1,
    )
    actor = ActorConfig(
        actor_id="actor-1",
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus-1",
    )
    scene = Scene(scene_id="scene-1", premise="A room must be cleared.")
    service = RehearsalService(
        settings=settings,
        corpus_service=FakeCorpusService(),
    )

    service.generate_pre_read_query(
        actor,
        scene,
        llm_settings=LLMSettings(
            model="override-pre-model",
            max_tokens=123,
            prompt_path=prompt_path,
            reasoning={"effort": "low"},
        ),
    )

    assert captured["kwargs"]["model"] == "override-pre-model"
    assert captured["kwargs"]["temperature"] == 0
    assert captured["kwargs"]["max_completion_tokens"] == 123
    assert captured["kwargs"]["reasoning"] == {"effort": "low"}
    assert captured["messages"][0].content == "OVERRIDE PRE PROMPT"
```

```python
def test_post_read_uses_effective_llm_settings_without_reasoning_key(
    tmp_path, monkeypatch
):
    prompt_path = tmp_path / "prompts" / "post_override.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("OVERRIDE POST PROMPT", encoding="utf-8")
    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def invoke(self, messages):
            captured["messages"] = messages

            class Response:
                content = "Use a restrained attachment pressure."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChat)
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        rehearsal_post_read=LLMSettings(
            model="post-default",
            temperature=0.2,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "post_default.md",
        ),
    )
    actor = ActorConfig(
        actor_id="actor-1",
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus-1",
    )
    scene = Scene(scene_id="scene-1", premise="A room must be cleared.")
    fragments = [
        RetrievedChunk(corpus_id="corpus-1", chunk_id="chunk-1", text="Fragment")
    ]
    service = RehearsalService(
        settings=settings,
        corpus_service=FakeCorpusService(),
    )

    service.generate_post_read_instruction(
        actor,
        scene,
        fragments,
        llm_settings=LLMSettings(prompt_path=prompt_path, max_tokens=321),
    )

    assert captured["kwargs"]["model"] == "post-default"
    assert captured["kwargs"]["temperature"] == 0.2
    assert captured["kwargs"]["max_completion_tokens"] == 321
    assert "reasoning" not in captured["kwargs"]
    assert captured["messages"][0].content == "OVERRIDE POST PROMPT"
```

- [ ] **Step 2: Run rehearsal tests and verify failure**

Run:

```powershell
pytest tests/test_rehearsal.py -q
```

Expected: tests fail because `generate_pre_read_query` and `generate_post_read_instruction` do not accept `llm_settings`, and old settings fields are still used.

- [ ] **Step 3: Update RehearsalService constructor and LLM call helpers**

In `storylab/rag_lab/rehearsal.py`, import `LLMSettings` and `merge_llm_settings`:

```python
from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SessionState,
    SourceReference,
)
```

Keep `query_prompt_path` and `post_read_prompt_path` constructor parameters only as compatibility shims by converting them into service-level `LLMSettings` overrides:

```python
        self._query_llm_override = (
            LLMSettings(prompt_path=Path(query_prompt_path))
            if query_prompt_path is not None
            else None
        )
        self._post_read_llm_override = (
            LLMSettings(prompt_path=Path(post_read_prompt_path))
            if post_read_prompt_path is not None
            else None
        )
```

Add resolver methods:

```python
    def resolve_pre_read_llm_settings(
        self, llm_settings: LLMSettings | None = None
    ) -> LLMSettings:
        return merge_llm_settings(
            self.settings.rehearsal_pre_read,
            self._query_llm_override,
            llm_settings,
        )

    def resolve_post_read_llm_settings(
        self, llm_settings: LLMSettings | None = None
    ) -> LLMSettings:
        return merge_llm_settings(
            self.settings.rehearsal_post_read,
            self._post_read_llm_override,
            llm_settings,
        )

    @property
    def query_prompt_path(self) -> Path:
        prompt_path = self.resolve_pre_read_llm_settings().prompt_path
        if prompt_path is None:
            raise RuntimeError("rehearsal pre-read prompt path unavailable")
        return prompt_path

    @property
    def post_read_prompt_path(self) -> Path:
        prompt_path = self.resolve_post_read_llm_settings().prompt_path
        if prompt_path is None:
            raise RuntimeError("rehearsal post-read prompt path unavailable")
        return prompt_path
```

Add a ChatOpenAI kwargs helper:

```python
def _chat_kwargs(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")
    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "api_key": SecretStr(settings.openrouter_api_key),
        "base_url": settings.openrouter_base_url,
        "temperature": llm_settings.temperature,
        "max_completion_tokens": llm_settings.max_tokens,
    }
    if llm_settings.reasoning is not None:
        kwargs["reasoning"] = llm_settings.reasoning
    return kwargs
```

- [ ] **Step 4: Update pre-read and post-read public methods**

Update signatures and body starts:

```python
    def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        llm_settings: LLMSettings | None = None,
    ) -> RehearsalQuery:
        effective_llm = self.resolve_pre_read_llm_settings(llm_settings)
        if effective_llm.prompt_path is None:
            raise RuntimeError("rehearsal pre-read prompt path unavailable")

        system_prompt = effective_llm.prompt_path.read_text(encoding="utf-8")
        human_prompt = _pre_read_human_input(
            actor, scene, self.settings.rehearsal_pre_read_query_count
        )

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(**_chat_kwargs(settings=self.settings, llm_settings=effective_llm))
```

Update post-read similarly:

```python
    def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
        llm_settings: LLMSettings | None = None,
    ) -> ActorRehearsalInstruction:
        effective_llm = self.resolve_post_read_llm_settings(llm_settings)
        if effective_llm.prompt_path is None:
            raise RuntimeError("rehearsal post-read prompt path unavailable")

        system_prompt = effective_llm.prompt_path.read_text(encoding="utf-8")
        human_prompt = _post_read_human_input(actor, scene, fragments)

        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(**_chat_kwargs(settings=self.settings, llm_settings=effective_llm))
```

- [ ] **Step 5: Run rehearsal tests and verify pass**

Run:

```powershell
pytest tests/test_rehearsal.py -q
```

Expected: all rehearsal tests pass after updating existing assertions from `settings.max_tokens` and flat model fields to `settings.rehearsal_pre_read` or `settings.rehearsal_post_read`.

- [ ] **Step 6: Commit Task 2**

Run:

```powershell
git add tests/test_rehearsal.py storylab/rag_lab/rehearsal.py
git commit -m "Resolve rehearsal LLM settings per call"
```

Expected: commit succeeds with only Task 2 files staged.

---

### Task 3: ActorService And TakeManager Actor-Level LLM Settings

**Files:**
- Modify: `tests/test_actor_service.py`
- Modify: `tests/test_take_manager.py`
- Modify: `storylab/rag_lab/actor_service.py`
- Modify: `storylab/rag_lab/take_manager.py`

- [ ] **Step 1: Add failing ActorService settings tests**

In `tests/test_actor_service.py`, update helpers to use `LLMSettings`, and replace the old actor override test with:

```python
from storylab.rag_lab.models import LLMSettings
```

```python
def test_actor_service_merges_default_actor_and_call_llm_settings(
    tmp_path, monkeypatch
):
    default_prompt = tmp_path / "prompts" / "default_actor.md"
    override_prompt = tmp_path / "prompts" / "override_actor.md"
    default_prompt.parent.mkdir(parents=True)
    default_prompt.write_text("DEFAULT ACTOR PROMPT", encoding="utf-8")
    override_prompt.write_text("OVERRIDE ACTOR PROMPT", encoding="utf-8")
    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def invoke(self, messages):
            captured["messages"] = messages

            class Response:
                content = "ACTION: watches\nLINE: I will stay."

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChat)
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        actor_turn=LLMSettings(
            model="default-model",
            temperature=0.2,
            max_tokens=500,
            prompt_path=default_prompt,
            reasoning={"effort": "low"},
        ),
    )
    actor = ActorConfig(
        actor_id="actor-1",
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus-1",
        llm_settings=LLMSettings(temperature=0.6),
    )
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-1",
        instruction="Keep pressure internal.",
        supporting_sources=[],
        created_at="2026-05-12T00:00:00+00:00",
    )
    service = ActorService(settings=settings)

    service.generate_turn(
        actor,
        instruction,
        llm_settings=LLMSettings(
            model="call-model",
            prompt_path=override_prompt,
            max_tokens=333,
        ),
    )

    assert captured["kwargs"]["model"] == "call-model"
    assert captured["kwargs"]["temperature"] == 0.6
    assert captured["kwargs"]["max_completion_tokens"] == 333
    assert captured["kwargs"]["reasoning"] == {"effort": "low"}
    assert captured["messages"][0].content == "OVERRIDE ACTOR PROMPT"
```

- [ ] **Step 2: Add failing TakeManager per-actor settings tests**

In `tests/test_take_manager.py`, add:

```python
from storylab.rag_lab.models import LLMSettings
```

```python
def test_take_manager_passes_per_actor_llm_settings_by_actor_id():
    calls = []

    class FakeActorService:
        def generate_turn(
            self,
            actor,
            instruction,
            scene=None,
            recent_dialogue=None,
            llm_settings=None,
        ):
            calls.append(
                {
                    "actor_id": actor.actor_id,
                    "llm_settings": llm_settings,
                    "recent_dialogue": list(recent_dialogue or []),
                }
            )
            return ActorTurn(
                raw_reply="ACTION: acts\nLINE: speaks",
                action="acts",
                line="speaks",
            )

    actors = [
        ActorConfig(
            actor_id="a",
            character_name="A",
            based_on_character="A",
            source_corpus_id="corpus-a",
        ),
        ActorConfig(
            actor_id="b",
            character_name="B",
            based_on_character="B",
            source_corpus_id="corpus-b",
        ),
    ]
    instructions = [
        ActorRehearsalInstruction(
            instruction_id="i-a",
            instruction="A instruction",
            supporting_sources=[],
            created_at="2026-05-12T00:00:00+00:00",
        ),
        ActorRehearsalInstruction(
            instruction_id="i-b",
            instruction="B instruction",
            supporting_sources=[],
            created_at="2026-05-12T00:00:00+00:00",
        ),
    ]
    scene = Scene(scene_id="scene-1", premise="Speak.")
    manager = TakeManager(actor_service=FakeActorService())

    manager.run_take(
        actors=actors,
        instructions=instructions,
        scene=scene,
        max_turns=2,
        actor_llm_settings={
            "a": LLMSettings(model="model-a"),
            "b": LLMSettings(model="model-b"),
        },
    )

    assert calls[0]["actor_id"] == "a"
    assert calls[0]["llm_settings"] == LLMSettings(model="model-a")
    assert calls[1]["actor_id"] == "b"
    assert calls[1]["llm_settings"] == LLMSettings(model="model-b")
```

```python
def test_take_manager_rejects_unknown_actor_llm_settings_key():
    manager = TakeManager(actor_service=object())
    actor = ActorConfig(
        actor_id="known",
        character_name="Known",
        based_on_character="Known",
        source_corpus_id="corpus",
    )
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction",
        instruction="Instruction",
        supporting_sources=[],
        created_at="2026-05-12T00:00:00+00:00",
    )

    with pytest.raises(ValueError, match="unknown actor_llm_settings actor_id"):
        manager.run_take(
            actors=[actor],
            instructions=[instruction],
            scene=Scene(scene_id="scene", premise="Premise"),
            max_turns=1,
            actor_llm_settings={"missing": LLMSettings(model="model")},
        )
```

- [ ] **Step 3: Run actor and take tests and verify failure**

Run:

```powershell
pytest tests/test_actor_service.py tests/test_take_manager.py -q
```

Expected: tests fail because `ActorService.generate_turn` does not accept `llm_settings`, and `TakeManager.run_take` does not accept `actor_llm_settings`.

- [ ] **Step 4: Update ActorService LLM resolution**

In `storylab/rag_lab/actor_service.py`, update imports:

```python
from typing import Any

from storylab.rag_lab.config import Settings, load_settings, merge_llm_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
)
```

Keep constructor `prompt_path` as a compatibility override:

```python
        self._prompt_llm_override = (
            LLMSettings(prompt_path=Path(prompt_path))
            if prompt_path is not None
            else None
        )
```

Add resolver and property:

```python
    def resolve_turn_llm_settings(
        self,
        actor: ActorConfig,
        llm_settings: LLMSettings | None = None,
    ) -> LLMSettings:
        return merge_llm_settings(
            self.settings.actor_turn,
            self._prompt_llm_override,
            actor.llm_settings,
            llm_settings,
        )

    @property
    def prompt_path(self) -> Path:
        prompt_path = merge_llm_settings(
            self.settings.actor_turn,
            self._prompt_llm_override,
        ).prompt_path
        if prompt_path is None:
            raise RuntimeError("actor prompt path unavailable")
        return prompt_path
```

Update `generate_turn` signature and LLM construction:

```python
    def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
        llm_settings: LLMSettings | None = None,
    ) -> ActorTurn:
        effective_llm = self.resolve_turn_llm_settings(actor, llm_settings)
        api_key = self.settings.openrouter_api_key
        if not effective_llm.model or not api_key:
            raise RuntimeError("actor turn model unavailable")
        if effective_llm.prompt_path is None:
            raise RuntimeError("actor prompt path unavailable")

        system_prompt = effective_llm.prompt_path.read_text(encoding="utf-8")
```

Construct kwargs with reasoning:

```python
        kwargs: dict[str, Any] = {
            "model": effective_llm.model,
            "api_key": SecretStr(api_key),
            "base_url": self.settings.openrouter_base_url,
            "temperature": effective_llm.temperature,
            "max_completion_tokens": effective_llm.max_tokens,
        }
        if effective_llm.reasoning is not None:
            kwargs["reasoning"] = effective_llm.reasoning
        chat = ChatOpenAI(**kwargs)
```

- [ ] **Step 5: Update TakeManager per-actor settings**

In `storylab/rag_lab/take_manager.py`, update imports and signature:

```python
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    LLMSettings,
    RecentDialogueEntry,
    Scene,
    TakeResult,
)
```

```python
    def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, LLMSettings] | None = None,
    ) -> TakeResult:
```

Validate unknown keys after existing actor validation:

```python
        actor_llm_settings = actor_llm_settings or {}
        known_actor_ids = {actor.actor_id for actor in actors}
        unknown_actor_ids = sorted(set(actor_llm_settings) - known_actor_ids)
        if unknown_actor_ids:
            raise ValueError(
                "unknown actor_llm_settings actor_id: "
                + ", ".join(unknown_actor_ids)
            )
```

Pass the active override:

```python
            turn = self.actor_service.generate_turn(
                actor,
                instruction,
                scene,
                recent_dialogue,
                llm_settings=actor_llm_settings.get(actor.actor_id),
            )
```

- [ ] **Step 6: Run actor and take tests and verify pass**

Run:

```powershell
pytest tests/test_actor_service.py tests/test_take_manager.py -q
```

Expected: all actor service and take manager tests pass.

- [ ] **Step 7: Commit Task 3**

Run:

```powershell
git add tests/test_actor_service.py tests/test_take_manager.py storylab/rag_lab/actor_service.py storylab/rag_lab/take_manager.py
git commit -m "Add actor-level LLM settings overrides"
```

Expected: commit succeeds with only Task 3 files staged.

---

### Task 4: Script And Log Migration

**Files:**
- Modify: `tests/test_run_pre_read.py`
- Modify: `tests/test_run_post_read.py`
- Modify: `tests/test_run_rehearsal_instruction.py`
- Modify: `tests/test_run_actor_turn.py`
- Modify: `tests/test_run_take.py`
- Modify: `tests/test_run_preset_rehearsal_and_take.py`
- Modify: `scripts/run_pre_read.py`
- Modify: `scripts/run_post_read.py`
- Modify: `scripts/run_rehearsal_instruction.py`
- Modify: `scripts/run_actor_turn.py`
- Modify: `scripts/run_take.py`
- Modify: `scripts/run_preset_rehearsal_and_take.py`
- Modify: `scripts/run_rag_lab.py`
- Modify: `scripts/run_retrieval.py`

- [ ] **Step 1: Add shared log assertion helper in script tests**

In each affected test file, replace direct `settings.chat_model`, `settings.temperature`, and `settings.max_tokens` expectations with `LLMSettings` expectations. Use this local helper pattern in files that assert log config:

```python
def _assert_logged_llm(
    payload: dict,
    *,
    model: str | None,
    temperature: float | None,
    max_tokens: int | None,
    prompt_path: Path,
    reasoning: dict | None = None,
) -> None:
    assert payload["llm"] == {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_path": str(prompt_path),
        "reasoning": reasoning,
    }
```

Update settings helpers to construct:

```python
Settings(
    project_root=tmp_path,
    openrouter_api_key="key",
    rehearsal_pre_read=LLMSettings(
        model="pre-model",
        temperature=0,
        max_tokens=800,
        prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
    ),
    rehearsal_post_read=LLMSettings(
        model="post-model",
        temperature=0.2,
        max_tokens=800,
        prompt_path=tmp_path / "prompts" / "rehearsal_post_read_json.md",
    ),
    actor_turn=LLMSettings(
        model="actor-model",
        temperature=0.2,
        max_tokens=800,
        prompt_path=tmp_path / "prompts" / "take_actor_prompt.md",
    ),
)
```

- [ ] **Step 2: Add failing actor-turn CLI override test**

In `tests/test_run_actor_turn.py`, add:

```python
def test_actor_turn_cli_model_and_temperature_become_llm_override(tmp_path):
    prompt_path = tmp_path / "prompts" / "take_actor_prompt.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("ACTOR PROMPT", encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key="key",
        actor_turn=LLMSettings(
            model="default-actor-model",
            temperature=0.2,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
    )
    actor_turn_input = build_actor_turn_input_from_cli(
        character_name="Olenka",
        based_on_character="Olenka",
        source_corpus_id="corpus",
        actor_instructions="Stay contained.",
        actor_id="actor",
        model_name="override-model",
        temperature=0.9,
    )

    assert actor_turn_input.actor.llm_settings == LLMSettings(
        model="override-model",
        temperature=0.9,
    )
    info = build_actor_turn_info(
        actor_turn_input=actor_turn_input,
        settings=settings,
        llm_settings=LLMSettings(
            model="override-model",
            temperature=0.9,
            max_tokens=800,
            prompt_path=prompt_path,
        ),
    )

    assert info["llm"]["model"] == "override-model"
    assert info["llm"]["temperature"] == 0.9
```

- [ ] **Step 3: Add failing run_take per-actor settings parser test**

In `tests/test_run_take.py`, add:

```python
def test_parse_actor_llm_settings_json_returns_mapping(tmp_path):
    prompt_a = tmp_path / "prompts" / "a.md"
    raw = json.dumps(
        {
            "actor-a": {
                "model": "model-a",
                "temperature": 0.4,
                "max_tokens": 500,
                "prompt_path": str(prompt_a),
                "reasoning": {"effort": "low"},
            }
        }
    )

    parsed = parse_actor_llm_settings_json(raw)

    assert parsed == {
        "actor-a": LLMSettings(
            model="model-a",
            temperature=0.4,
            max_tokens=500,
            prompt_path=prompt_a,
            reasoning={"effort": "low"},
        )
    }
```

- [ ] **Step 4: Run script tests and verify failure**

Run:

```powershell
pytest tests/test_run_pre_read.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py tests/test_run_actor_turn.py tests/test_run_take.py tests/test_run_preset_rehearsal_and_take.py -q
```

Expected: tests fail because scripts still read flat settings fields and do not parse `LLMSettings` overrides.

- [ ] **Step 5: Add script logging helper pattern**

In each script that logs an LLM call, replace `"model_names"` plus `"configuration"` blocks for LLM parameters with:

```python
def build_llm_log_info(llm_settings: LLMSettings) -> dict[str, Any]:
    return {
        "model": llm_settings.model,
        "temperature": llm_settings.temperature,
        "max_tokens": llm_settings.max_tokens,
        "prompt_path": (
            str(llm_settings.prompt_path)
            if llm_settings.prompt_path is not None
            else None
        ),
        "reasoning": llm_settings.reasoning,
    }
```

Use it in payloads as:

```python
"llm": build_llm_log_info(effective_llm_settings)
```

Keep `"openrouter_base_url": settings.openrouter_base_url` in a provider block:

```python
"provider": {
    "openrouter_base_url": settings.openrouter_base_url,
}
```

- [ ] **Step 6: Update `run_pre_read.py`**

Update `build_pre_read_query_info` signature:

```python
def build_pre_read_query_info(
    *,
    character_name: str,
    based_on_character: str,
    scene_text: str,
    actor_id: str,
    source_corpus_id: str,
    scene_id: str,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
```

Return:

```python
    return {
        "input": {
            "scene_character_name": character_name,
            "based_on_character_name": based_on_character,
            "scene": scene_text,
            "actor_id": actor_id,
            "source_corpus_id": source_corpus_id,
            "scene_id": scene_id,
        },
        "llm": build_llm_log_info(llm_settings),
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
        "configuration": {
            "rehearsal_pre_read_query_count": settings.rehearsal_pre_read_query_count,
        },
    }
```

In `main()`, compute:

```python
    llm_settings = service.resolve_pre_read_llm_settings()
    query_plan = service.generate_pre_read_query(actor, scene)
```

Pass `llm_settings=llm_settings` into `build_pre_read_query_info`.

- [ ] **Step 7: Update `run_post_read.py`**

Update `build_post_read_info` signature to accept `llm_settings: LLMSettings` instead of `post_read_prompt_path: Path`, and return:

```python
    info: dict[str, Any] = {
        "input": input_info,
        "llm": build_llm_log_info(llm_settings),
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
    }
```

In `main()`:

```python
    service = RehearsalService(settings=settings)
    llm_settings = service.resolve_post_read_llm_settings()
    instruction = service.generate_post_read_instruction(
        actor=post_read_input.actor,
        scene=post_read_input.scene,
        fragments=post_read_input.retrieved_chunks,
        llm_settings=llm_settings,
    )
```

- [ ] **Step 8: Update `run_actor_turn.py`**

In `build_actor_turn_input_from_cli`, replace `model_name` and `temperature` assignment on `ActorConfig` with:

```python
            llm_settings=LLMSettings(
                model=model_name,
                temperature=temperature,
            ),
```

In `load_actor_turn_input_from_instruction_log`, pass the same `llm_settings` into `ActorConfig`.

Update `build_actor_turn_info` signature:

```python
def build_actor_turn_info(
    *,
    actor_turn_input: ActorTurnInput,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
```

Return:

```python
    info: dict[str, Any] = {
        "input": {
            "mode": actor_turn_input.input_mode,
            "character_name": actor_turn_input.actor.character_name,
            "actor_id": actor_turn_input.actor.actor_id,
            "based_on_character": actor_turn_input.actor.based_on_character,
            "source_corpus_id": actor_turn_input.actor.source_corpus_id,
            "instruction_id": actor_turn_input.instruction.instruction_id,
            "scene_state": "",
            "recent_dialogue": "",
        },
        "llm": build_llm_log_info(llm_settings),
        "provider": {
            "openrouter_base_url": settings.openrouter_base_url,
        },
    }
```

In `build_actor_turn_experiment`:

```python
    service = ActorService(settings=resolved_settings)
    llm_settings = service.resolve_turn_llm_settings(actor_turn_input.actor)
    actor_turn = service.generate_turn(
        actor_turn_input.actor,
        actor_turn_input.instruction,
        llm_settings=llm_settings,
    )
```

- [ ] **Step 9: Update `run_take.py`**

Add parser argument:

```python
    parser.add_argument(
        "--actor-llm-settings-json",
        default=None,
        help="JSON object mapping actor_id to LLMSettings-compatible overrides.",
    )
```

Add parser helper:

```python
def parse_actor_llm_settings_json(
    raw_json: str | None,
) -> dict[str, LLMSettings]:
    if raw_json is None:
        return {}
    payload = json.loads(raw_json)
    if not isinstance(payload, dict):
        raise ValueError("actor LLM settings must be a JSON object.")
    return {
        str(actor_id): LLMSettings.model_validate(settings)
        for actor_id, settings in payload.items()
    }
```

Update `build_take_experiment` signature:

```python
def build_take_experiment(
    *,
    take_input: TakeInput,
    max_turns: int,
    actor_llm_settings: dict[str, LLMSettings] | None = None,
    settings: Settings | None = None,
) -> TakeExperiment:
```

Pass into manager:

```python
    actor_service = ActorService(settings=resolved_settings)
    manager = TakeManager(actor_service=actor_service)
    take_result = manager.run_take(
        actors=take_input.actors,
        instructions=take_input.instructions,
        scene=take_input.scene,
        max_turns=max_turns,
        actor_llm_settings=actor_llm_settings,
    )
```

Update `build_take_info` signature so it can log resolved per-actor settings:

```python
def build_take_info(
    *,
    take_input: TakeInput,
    max_turns: int,
    settings: Settings,
    actor_service: ActorService,
    actor_llm_settings: dict[str, LLMSettings] | None,
) -> dict[str, Any]:
```

Log per-actor settings with a helper:

```python
def build_actor_llm_settings_log(
    *,
    actor_service: ActorService,
    actors: list[ActorConfig],
    actor_llm_settings: dict[str, LLMSettings] | None,
) -> dict[str, dict[str, Any]]:
    actors_by_id = {actor.actor_id: actor for actor in actors}
    return {
        actor_id: build_llm_log_info(
            actor_service.resolve_turn_llm_settings(
                actors_by_id[actor_id],
                override,
            )
        )
        for actor_id, override in (actor_llm_settings or {}).items()
    }
```

Include it in `build_take_info` output as:

```python
        "llm": {
            "actor_turn_default": build_llm_log_info(settings.actor_turn),
            "actor_overrides": build_actor_llm_settings_log(
                actor_service=actor_service,
                actors=take_input.actors,
                actor_llm_settings=actor_llm_settings,
            ),
        },
```

- [ ] **Step 10: Update preset scripts**

In `scripts/run_preset_rehearsal_and_take.py` and `scripts/run_rehearsal_instruction.py`, add optional actor field:

```python
class PresetActor(BaseModel):
    actor_id: str
    scene_character_name: str
    based_on_character_name: str
    source_corpus_id: str
    llm_settings: LLMSettings | None = None
```

When building `ActorConfig`, pass:

```python
        llm_settings=actor.llm_settings,
```

When calling `TakeManager.run_take`, build:

```python
    actor_llm_settings = {
        actor.actor_id: actor.llm_settings
        for actor in preset.actors
        if actor.llm_settings is not None
    }
```

and pass `actor_llm_settings=actor_llm_settings`.

- [ ] **Step 11: Update retrieval and legacy smoke scripts**

In `scripts/run_retrieval.py`, keep retrieval-only behavior and replace `settings.rag_runs_dir` with `settings.rag_runs_dir` property or `settings.runs_dir / "rag_lab"`. In `scripts/run_rag_lab.py`, replace `settings.chat_model`, `settings.temperature`, and `settings.max_tokens` with `settings.actor_turn.model`, `settings.actor_turn.temperature`, and `settings.actor_turn.max_tokens`.

- [ ] **Step 12: Run script tests and verify pass**

Run:

```powershell
pytest tests/test_run_pre_read.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py tests/test_run_actor_turn.py tests/test_run_take.py tests/test_run_preset_rehearsal_and_take.py -q
```

Expected: all script tests pass.

- [ ] **Step 13: Commit Task 4**

Run:

```powershell
git add tests/test_run_pre_read.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py tests/test_run_actor_turn.py tests/test_run_take.py tests/test_run_preset_rehearsal_and_take.py scripts/run_pre_read.py scripts/run_post_read.py scripts/run_rehearsal_instruction.py scripts/run_actor_turn.py scripts/run_take.py scripts/run_preset_rehearsal_and_take.py scripts/run_rag_lab.py scripts/run_retrieval.py
git commit -m "Migrate run scripts to resolved LLM settings"
```

Expected: commit succeeds with only Task 4 files staged.

---

### Task 5: Documentation, Environment Example, UML, And Verification

**Files:**
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `docs/uml-class-sessions-op.mmd`
- Existing tests and modified code.

- [ ] **Step 1: Update `.env.example`**

Replace `.env.example` contents with:

```text
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=
```

The blank `OPENROUTER_BASE_URL` entry documents the supported local override while keeping model names and retrieval defaults out of env.

- [ ] **Step 2: Update README setup section**

Replace the current `.env` block in `README.md` with:

```text
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=
```

Add this settings block immediately after it:

````markdown
Non-secret model, prompt, path, embedding, and rehearsal defaults live in
`settings.json`. Edit that file to choose default models and prompt files:

```json
{
  "llm": {
    "rehearsal_pre_read": {
      "model": "provider/model-name",
      "temperature": 0,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_pre_read_query.md",
      "reasoning": null
    },
    "rehearsal_post_read": {
      "model": "provider/model-name",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_post_read_json.md",
      "reasoning": null
    },
    "actor_turn": {
      "model": "provider/model-name",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    }
  }
}
```
````

Update text that references `REHEARSAL_RETRIEVAL_TOP_K` to say `settings.json` field `rehearsal.retrieval_top_k`.

- [ ] **Step 3: Update UML fields**

In `docs/uml-class-sessions-op.mmd`, remove `+current_prompt_id` from actor and director classes. Do not add a full prompt registry or prompt snapshot UML.

- [ ] **Step 4: Run full verification**

Run:

```powershell
pytest -q
ruff check .
pyright
```

Expected: all three commands pass. If a failure is unrelated to these changes, record the exact command, failing test or diagnostic, and the file/line in the final implementation report.

- [ ] **Step 5: Commit Task 5**

Run:

```powershell
git add .env.example README.md docs/uml-class-sessions-op.mmd
git commit -m "Document JSON settings configuration"
```

Expected: commit succeeds with only Task 5 files staged.

---

## Final Review Checklist

- [ ] `settings.json` is tracked and contains no secrets.
- [ ] `.env.example` no longer lists model names, retrieval defaults, or embedding defaults.
- [ ] `ActorConfig` no longer has `model_name`, `temperature`, or `current_prompt_id`.
- [ ] `DirectorConfig` no longer has `current_prompt_id`.
- [ ] `LLMSettings.reasoning` is passed to `ChatOpenAI` only when not `None`.
- [ ] Prompt files are read from the effective resolved `prompt_path` at invocation time.
- [ ] `TakeManager.run_take` supports different LLM settings for different actors in the same take.
- [ ] Run logs include resolved `model`, `temperature`, `max_tokens`, `prompt_path`, and `reasoning`.
- [ ] `pytest -q`, `ruff check .`, and `pyright` have fresh results.
