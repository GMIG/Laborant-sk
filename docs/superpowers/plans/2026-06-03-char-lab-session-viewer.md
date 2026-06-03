# Char Lab Session Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `char_lab_session_viewer`, a separate technical Streamlit helper for inspecting, editing, loading, saving, rehearsing, and running takes against one active `CoreSession`.

**Architecture:** Create a new UI package beside `char_lab_streamlit` that imports `char_lab` core services directly and never imports `ProducerAgent`. Keep all mutable Streamlit state in `state.py`, keep JSON/session/settings logic in pure helper modules, and make `session_page.py` a reusable page that `app.py` wraps for standalone use.

**Tech Stack:** Python 3, Streamlit, Pydantic v2, `char_lab` services/models, `streamlit-code-editor` behind a local fallback adapter, pytest, ruff, pyright.

---

## File Structure

Create:

- `char_lab_session_viewer/__init__.py`: package marker.
- `char_lab_session_viewer/app.py`: standalone `streamlit run` entrypoint.
- `char_lab_session_viewer/session_page.py`: reusable `render_session_page` function.
- `char_lab_session_viewer/state.py`: namespaced Streamlit state keys and state mutation helpers.
- `char_lab_session_viewer/handoff.py`: validation for initial `CoreSession`, JSON, or path handoff inputs.
- `char_lab_session_viewer/session_io.py`: session file listing, load, save.
- `char_lab_session_viewer/session_editor.py`: JSON serialization, validation, draft session creation.
- `char_lab_session_viewer/settings_io.py`: sectioned `settings.json` read, sanitize, validate, write, effective redaction.
- `char_lab_session_viewer/settings_panel.py`: settings panel rendering and button handling.
- `char_lab_session_viewer/commands.py`: full rehearsal, staged rehearsal, commit, take commands.
- `char_lab_session_viewer/editor_adapter.py`: syntax-highlighted JSON editor adapter with `st.text_area` fallback.
- `char_lab_session_viewer/components.py`: page components and pure HTML helpers.
- `tests/session_viewer/test_session_editor.py`
- `tests/session_viewer/test_session_io.py`
- `tests/session_viewer/test_handoff.py`
- `tests/session_viewer/test_settings_io.py`
- `tests/session_viewer/test_commands.py`
- `tests/session_viewer/test_components.py`
- `tests/session_viewer/test_editor_adapter.py`
- `tests/session_viewer/test_state.py`
- `tests/session_viewer/test_session_page.py`

Modify:

- `requirements.txt`: add `streamlit-code-editor`.

Do not modify:

- `char_lab_streamlit/`
- `char_lab/services/producer.py`
- `char_lab/models.py`, unless a plan step explicitly discovers a model incompatibility that cannot be solved in the viewer package.

---

### Task 1: Session JSON Editor Core

**Files:**
- Create: `char_lab_session_viewer/__init__.py`
- Create: `char_lab_session_viewer/session_editor.py`
- Test: `tests/session_viewer/test_session_editor.py`

- [ ] **Step 1: Write the failing session editor tests**

Create `tests/session_viewer/test_session_editor.py`:

```python
from __future__ import annotations

import json

import pytest

from char_lab.models import ActorConfig, CoreSession, LLMSettings, Scene
from char_lab_session_viewer.session_editor import (
    SessionJsonError,
    apply_session_json,
    make_draft_session,
    session_to_json_text,
)


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="draft",
        scene=Scene(scene_id="scene-a", description="A room must be cleared."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
                llm_settings=LLMSettings(model="openai/gpt-4.1-mini"),
            )
        ],
        default_max_turns=4,
        rehearsal_top_k=3,
        rehearsal_evidence_category_count=2,
    )


def test_session_to_json_text_uses_model_json_shape() -> None:
    text = session_to_json_text(_session())

    payload = json.loads(text)
    assert payload["session_id"] == "session-a"
    assert payload["scene"]["scene_id"] == "scene-a"
    assert payload["actors"][0]["llm_settings"]["model"] == "openai/gpt-4.1-mini"
    assert text.endswith("\n")


def test_apply_session_json_validates_core_session() -> None:
    text = session_to_json_text(_session())

    applied = apply_session_json(text)

    assert applied == _session()
    assert applied is not _session()


def test_apply_session_json_rejects_invalid_json() -> None:
    with pytest.raises(SessionJsonError, match="Session JSON must be valid JSON"):
        apply_session_json("{bad json")


def test_apply_session_json_rejects_non_object_json() -> None:
    with pytest.raises(SessionJsonError, match="Session JSON must be a JSON object"):
        apply_session_json("[]")


def test_apply_session_json_reports_model_validation_errors() -> None:
    payload = _session().model_dump(mode="json")
    payload.pop("scene")

    with pytest.raises(SessionJsonError, match="scene"):
        apply_session_json(json.dumps(payload))


def test_make_draft_session_is_minimal_valid_core_session() -> None:
    session = make_draft_session()

    assert session.session_id == "session-viewer-draft"
    assert session.status == "draft"
    assert session.scene.scene_id == "scene"
    assert session.scene.description == ""
    assert session.actors == []
    assert session.rehearsal_results == []
    assert session.latest_take_result is None
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_session_editor.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'char_lab_session_viewer'`.

- [ ] **Step 3: Add the package marker**

Create `char_lab_session_viewer/__init__.py`:

```python
"""Technical Streamlit session viewer for Char Lab."""
```

- [ ] **Step 4: Implement `session_editor.py`**

Create `char_lab_session_viewer/session_editor.py`:

```python
from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from char_lab.models import CoreSession, Scene


class SessionJsonError(ValueError):
    """Raised when editable session JSON cannot become a CoreSession."""


def session_to_json_text(session: CoreSession) -> str:
    return (
        json.dumps(
            session.model_dump(mode="json"),
            indent=2,
            ensure_ascii=True,
        )
        + "\n"
    )


def apply_session_json(text: str) -> CoreSession:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SessionJsonError(
            f"Session JSON must be valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise SessionJsonError("Session JSON must be a JSON object.")

    try:
        return CoreSession.model_validate(payload).model_copy(deep=True)
    except ValidationError as exc:
        raise SessionJsonError(str(exc)) from exc


def make_draft_session() -> CoreSession:
    return CoreSession(
        session_id="session-viewer-draft",
        status="draft",
        scene=Scene(scene_id="scene", description=""),
        actors=[],
    )


def json_text_from_value(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"
```

- [ ] **Step 5: Run the session editor tests**

Run:

```powershell
pytest tests/session_viewer/test_session_editor.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```powershell
git add char_lab_session_viewer/__init__.py char_lab_session_viewer/session_editor.py tests/session_viewer/test_session_editor.py
git commit -m "Add session viewer JSON editor core"
```

---

### Task 2: Session File IO And Handoff Boundary

**Files:**
- Create: `char_lab_session_viewer/session_io.py`
- Create: `char_lab_session_viewer/handoff.py`
- Test: `tests/session_viewer/test_session_io.py`
- Test: `tests/session_viewer/test_handoff.py`

- [ ] **Step 1: Write failing session IO tests**

Create `tests/session_viewer/test_session_io.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab.models import ActorConfig, CoreSession, Scene
from char_lab_session_viewer.session_io import (
    SessionFileError,
    list_session_files,
    load_session_file,
    save_session_file,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _session(session_id: str = "session-a", status: str = "draft") -> CoreSession:
    return CoreSession(
        session_id=session_id,
        status=status,
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            )
        ],
    )


def _write(path: Path, session: CoreSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(session.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )


def test_list_session_files_returns_json_newest_first(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    older = settings.runs_dir / "sessions" / "older.json"
    newer = settings.runs_dir / "sessions" / "newer.json"
    ignored = settings.runs_dir / "sessions" / "ignored.txt"
    _write(older, _session("older"))
    _write(newer, _session("newer"))
    ignored.write_text("ignored", encoding="utf-8")
    older.touch()
    newer.touch()

    assert list_session_files(settings) == [newer, older]


def test_load_session_file_validates_core_session(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    _write(path, _session("loaded"))

    session = load_session_file(path)

    assert session.session_id == "loaded"
    assert session.scene.scene_id == "scene-a"


def test_load_session_file_migrates_legacy_rehearsal_payload(tmp_path: Path) -> None:
    payload = _session("legacy", status="draft").model_dump(mode="json")
    payload["rehearsal_instructions"] = []
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    session = load_session_file(path)

    assert session.session_id == "legacy"
    assert session.rehearsal_results == []


def test_load_session_file_rejects_non_object_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(SessionFileError, match="session file must be a JSON object"):
        load_session_file(path)


def test_save_session_file_uses_explicit_path(tmp_path: Path) -> None:
    path = tmp_path / "out" / "session.json"
    session = _session("saved")

    saved_path = save_session_file(session, path=path)

    assert saved_path == path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == session.model_dump(mode="json")


def test_save_session_file_uses_service_default_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    session = _session("saved")

    saved_path = save_session_file(session, settings=settings)

    assert saved_path.parent == settings.runs_dir / "sessions"
    assert saved_path.name.endswith("_saved_draft.json")
```

- [ ] **Step 2: Write failing handoff tests**

Create `tests/session_viewer/test_handoff.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.models import CoreSession, Scene
from char_lab_session_viewer.handoff import HandoffError, resolve_initial_session


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[],
    )


def test_resolve_initial_session_accepts_core_session() -> None:
    session = _session()

    resolved = resolve_initial_session(initial_session=session)

    assert resolved == session
    assert resolved is not session


def test_resolve_initial_session_accepts_json_string() -> None:
    text = json.dumps(_session().model_dump(mode="json"))

    resolved = resolve_initial_session(initial_session_json=text)

    assert resolved.session_id == "session-a"


def test_resolve_initial_session_accepts_json_object() -> None:
    payload = _session().model_dump(mode="json")

    resolved = resolve_initial_session(initial_session_json=payload)

    assert resolved.session_id == "session-a"


def test_resolve_initial_session_accepts_file_path(tmp_path: Path) -> None:
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps(_session().model_dump(mode="json")),
        encoding="utf-8",
    )

    resolved = resolve_initial_session(initial_session_path=path)

    assert resolved.session_id == "session-a"


def test_resolve_initial_session_rejects_multiple_sources() -> None:
    with pytest.raises(HandoffError, match="Only one initial session source"):
        resolve_initial_session(
            initial_session=_session(),
            initial_session_json={},
        )


def test_resolve_initial_session_returns_none_without_input() -> None:
    assert resolve_initial_session() is None
```

- [ ] **Step 3: Run the tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_session_io.py tests/session_viewer/test_handoff.py -q
```

Expected: FAIL with missing `session_io` and `handoff` modules.

- [ ] **Step 4: Implement `session_io.py`**

Create `char_lab_session_viewer/session_io.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from char_lab.config import Settings
from char_lab.models import CoreSession
from char_lab.services.session import SessionService


class SessionFileError(ValueError):
    """Raised when a session file cannot be loaded or saved."""


def list_session_files(settings: Settings) -> list[Path]:
    sessions_dir = settings.runs_dir / "sessions"
    if not sessions_dir.exists():
        return []
    return sorted(
        [path for path in sessions_dir.glob("*.json") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SessionFileError(f"session file must be valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise SessionFileError("session file must be a JSON object")
    return payload


def load_session_file(path: Path | str) -> CoreSession:
    session_path = Path(path)
    payload = _load_payload(session_path)
    try:
        migrated = SessionService._migrate_legacy_rehearsal_payload(payload)
        return CoreSession.model_validate(migrated).model_copy(deep=True)
    except (ValidationError, ValueError) as exc:
        raise SessionFileError(str(exc)) from exc


def save_session_file(
    session: CoreSession,
    *,
    settings: Settings | None = None,
    path: Path | str | None = None,
) -> Path:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(session.model_dump(mode="json"), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return output_path

    service = SessionService(settings=settings)
    return service.save_to_json_file(cast(CoreSession, session.model_copy(deep=True)))
```

- [ ] **Step 5: Implement `handoff.py`**

Create `char_lab_session_viewer/handoff.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from char_lab.models import CoreSession
from char_lab_session_viewer.session_editor import SessionJsonError, apply_session_json
from char_lab_session_viewer.session_io import SessionFileError, load_session_file


class HandoffError(ValueError):
    """Raised when initial session handoff input is ambiguous or invalid."""


def resolve_initial_session(
    *,
    initial_session: CoreSession | None = None,
    initial_session_json: str | dict[str, Any] | None = None,
    initial_session_path: Path | str | None = None,
) -> CoreSession | None:
    supplied = [
        initial_session is not None,
        initial_session_json is not None,
        initial_session_path is not None,
    ]
    if sum(supplied) > 1:
        raise HandoffError("Only one initial session source may be supplied.")
    if initial_session is not None:
        return initial_session.model_copy(deep=True)
    if initial_session_json is not None:
        text = (
            json.dumps(initial_session_json, ensure_ascii=True)
            if isinstance(initial_session_json, dict)
            else initial_session_json
        )
        try:
            return apply_session_json(text)
        except SessionJsonError as exc:
            raise HandoffError(str(exc)) from exc
    if initial_session_path is not None:
        try:
            return load_session_file(initial_session_path)
        except SessionFileError as exc:
            raise HandoffError(str(exc)) from exc
    return None
```

- [ ] **Step 6: Run the session IO and handoff tests**

Run:

```powershell
pytest tests/session_viewer/test_session_io.py tests/session_viewer/test_handoff.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```powershell
git add char_lab_session_viewer/session_io.py char_lab_session_viewer/handoff.py tests/session_viewer/test_session_io.py tests/session_viewer/test_handoff.py
git commit -m "Add session viewer file IO and handoff"
```

---

### Task 3: Settings IO

**Files:**
- Create: `char_lab_session_viewer/settings_io.py`
- Test: `tests/session_viewer/test_settings_io.py`

- [ ] **Step 1: Write failing settings IO tests**

Create `tests/session_viewer/test_settings_io.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab_session_viewer.settings_io import (
    SettingsJsonError,
    effective_settings_json,
    load_raw_settings_payload,
    payload_to_settings,
    sanitize_settings_payload,
    settings_payload_to_json_text,
    write_settings_payload,
)


def _payload() -> dict[str, object]:
    return {
        "paths": {"corpora_dir": "corpora", "runs_dir": "runs"},
        "provider": {
            "openrouter_base_url": "https://example.invalid/v1",
            "ollama_base_url": "http://localhost:11434",
        },
        "embeddings": {
            "model": "text-embedding-3-small",
            "fallback_model": "deterministic-hash-v1",
        },
        "llm": {
            "rehearsal_pre_read": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0,
                "max_tokens": 800,
                "prompt_path": "prompts/rehearsal_pre_read_query.md",
                "reasoning": None,
            },
            "rehearsal_post_read": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0.2,
                "max_tokens": 800,
                "prompt_path": "prompts/rehearsal_post_read_json.md",
                "reasoning": None,
            },
            "actor_turn": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0.2,
                "max_tokens": 800,
                "prompt_path": "prompts/take_actor_prompt.md",
                "reasoning": None,
            },
            "producer_agent": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0,
                "max_tokens": 800,
                "prompt_path": "prompts/producer_agent_prompt.md",
                "reasoning": None,
            },
        },
        "rehearsal": {"pre_read_query_count": 3, "retrieval_top_k": 3},
        "async_limits": {
            "max_concurrent_actor_rehearsals": 2,
            "max_concurrent_retrievals": 3,
            "max_concurrent_ingestions": 1,
        },
    }


def test_load_raw_settings_payload_returns_empty_object_when_missing(
    tmp_path: Path,
) -> None:
    assert load_raw_settings_payload(tmp_path) == {}


def test_load_raw_settings_payload_reads_json_object(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(_payload()),
        encoding="utf-8",
    )

    assert load_raw_settings_payload(tmp_path)["paths"] == {
        "corpora_dir": "corpora",
        "runs_dir": "runs",
    }


def test_load_raw_settings_payload_rejects_non_object(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text("[]", encoding="utf-8")

    with pytest.raises(SettingsJsonError, match="settings.json must contain a JSON object"):
        load_raw_settings_payload(tmp_path)


def test_payload_to_settings_matches_sectioned_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")

    settings = payload_to_settings(tmp_path, _payload())

    assert settings.project_root == tmp_path.resolve()
    assert settings.openrouter_api_key == "secret-key"
    assert settings.openrouter_base_url == "https://example.invalid/v1"
    assert settings.actor_turn.model == "openai/gpt-4.1-mini"
    assert settings.actor_turn.prompt_path == tmp_path / "prompts" / "take_actor_prompt.md"
    assert settings.rehearsal_pre_read_query_count == 3


def test_payload_to_settings_rejects_invalid_section_shape(tmp_path: Path) -> None:
    payload = _payload()
    payload["llm"] = []

    with pytest.raises(SettingsJsonError, match="settings.json section 'llm' must be an object"):
        payload_to_settings(tmp_path, payload)


def test_sanitize_settings_payload_removes_secrets_and_unknown_sections(tmp_path: Path) -> None:
    payload = _payload()
    payload["openrouter_api_key"] = "secret"
    payload["unexpected"] = {"value": True}
    provider = payload["provider"]
    assert isinstance(provider, dict)
    provider["openrouter_api_key"] = "secret"

    sanitized = sanitize_settings_payload(tmp_path, payload)

    assert "openrouter_api_key" not in sanitized
    assert "unexpected" not in sanitized
    assert "openrouter_api_key" not in sanitized["provider"]


def test_write_settings_payload_writes_sanitized_sectioned_file(tmp_path: Path) -> None:
    payload = _payload()
    payload["openrouter_api_key"] = "secret"

    path = write_settings_payload(tmp_path, payload)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "settings.json"
    assert "openrouter_api_key" not in saved
    assert saved["paths"]["runs_dir"] == "runs"


def test_effective_settings_json_redacts_api_key(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, openrouter_api_key="secret-key")

    text = effective_settings_json(settings)
    payload = json.loads(text)

    assert payload["openrouter_api_key"] == "[present]"
    assert "secret-key" not in text


def test_settings_payload_to_json_text_is_pretty_and_ascii() -> None:
    text = settings_payload_to_json_text({"provider": {"ollama_base_url": "http://x"}})

    assert text == '{\n  "provider": {\n    "ollama_base_url": "http://x"\n  }\n}\n'
```

- [ ] **Step 2: Run the settings tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_settings_io.py -q
```

Expected: FAIL with `ModuleNotFoundError` for `char_lab_session_viewer.settings_io`.

- [ ] **Step 3: Implement `settings_io.py`**

Create `char_lab_session_viewer/settings_io.py`:

```python
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from char_lab.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_BASE_URL,
    Settings,
    merge_llm_settings,
)
from char_lab.models import LLMSettings


SETTINGS_SECTIONS = (
    "paths",
    "provider",
    "embeddings",
    "llm",
    "rehearsal",
    "async_limits",
)


class SettingsJsonError(ValueError):
    """Raised when settings JSON cannot become sanitized runtime settings."""


def settings_payload_to_json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True) + "\n"


def load_raw_settings_payload(project_root: Path | str) -> dict[str, Any]:
    settings_path = Path(project_root) / "settings.json"
    if not settings_path.exists():
        return {}
    try:
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SettingsJsonError(f"settings.json must be valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise SettingsJsonError("settings.json must contain a JSON object")
    return payload


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise SettingsJsonError(f"settings.json section {name!r} must be an object")
    return section


def _llm_settings(
    llm_section: dict[str, Any],
    phase_name: str,
    default: LLMSettings,
) -> LLMSettings:
    value = llm_section.get(phase_name, {})
    if not isinstance(value, dict):
        raise SettingsJsonError(f"settings.json llm.{phase_name} must be an object")
    return merge_llm_settings(default, LLMSettings.model_validate(value))


def payload_to_settings(project_root: Path | str, payload: dict[str, Any]) -> Settings:
    root = Path(project_root).resolve()
    paths = _section(payload, "paths")
    provider = _section(payload, "provider")
    embeddings = _section(payload, "embeddings")
    llm = _section(payload, "llm")
    rehearsal = _section(payload, "rehearsal")
    async_limits = _section(payload, "async_limits")
    defaults = Settings(project_root=root)
    try:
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
            ollama_base_url=(
                os.getenv("OLLAMA_BASE_URL")
                or provider.get("ollama_base_url")
                or DEFAULT_OLLAMA_BASE_URL
            ),
            embedding_model=embeddings.get("model"),
            fallback_embedding_model=(
                embeddings.get("fallback_model") or defaults.fallback_embedding_model
            ),
            rehearsal_pre_read=_llm_settings(
                llm,
                "rehearsal_pre_read",
                defaults.rehearsal_pre_read,
            ),
            rehearsal_post_read=_llm_settings(
                llm,
                "rehearsal_post_read",
                defaults.rehearsal_post_read,
            ),
            actor_turn=_llm_settings(llm, "actor_turn", defaults.actor_turn),
            producer_agent=_llm_settings(llm, "producer_agent", defaults.producer_agent),
            rehearsal_pre_read_query_count=(
                rehearsal["pre_read_query_count"]
                if "pre_read_query_count" in rehearsal
                else defaults.rehearsal_pre_read_query_count
            ),
            rehearsal_retrieval_top_k=(
                rehearsal["retrieval_top_k"]
                if "retrieval_top_k" in rehearsal
                else defaults.rehearsal_retrieval_top_k
            ),
            max_concurrent_actor_rehearsals=async_limits.get(
                "max_concurrent_actor_rehearsals",
                defaults.max_concurrent_actor_rehearsals,
            ),
            max_concurrent_retrievals=async_limits.get(
                "max_concurrent_retrievals",
                defaults.max_concurrent_retrievals,
            ),
            max_concurrent_ingestions=async_limits.get(
                "max_concurrent_ingestions",
                defaults.max_concurrent_ingestions,
            ),
        )
    except (ValidationError, ValueError) as exc:
        raise SettingsJsonError(str(exc)) from exc


def sanitize_settings_payload(
    project_root: Path | str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for section_name in SETTINGS_SECTIONS:
        section = _section(payload, section_name)
        clean_section = dict(section)
        clean_section.pop("openrouter_api_key", None)
        sanitized[section_name] = clean_section
    sanitized.pop("openrouter_api_key", None)
    payload_to_settings(Path(project_root), sanitized)
    return sanitized


def write_settings_payload(
    project_root: Path | str,
    payload: dict[str, Any],
) -> Path:
    root = Path(project_root)
    sanitized = sanitize_settings_payload(root, payload)
    settings_path = root / "settings.json"
    settings_path.write_text(settings_payload_to_json_text(sanitized), encoding="utf-8")
    return settings_path


def effective_settings_json(settings: Settings) -> str:
    payload = settings.model_dump(mode="json")
    payload["openrouter_api_key"] = (
        "[present]" if settings.openrouter_api_key else "[missing]"
    )
    return settings_payload_to_json_text(payload)
```

- [ ] **Step 4: Run the settings IO tests**

Run:

```powershell
pytest tests/session_viewer/test_settings_io.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```powershell
git add char_lab_session_viewer/settings_io.py tests/session_viewer/test_settings_io.py
git commit -m "Add session viewer settings IO"
```

---

### Task 4: Runtime Commands And Partial Rehearsal State

**Files:**
- Create: `char_lab_session_viewer/commands.py`
- Test: `tests/session_viewer/test_commands.py`

- [ ] **Step 1: Write failing command tests**

Create `tests/session_viewer/test_commands.py`:

```python
from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorTurn,
    CoreSession,
    RecentDialogueEntry,
    RehearsalQuery,
    RehearsalQueryItem,
    RetrievedChunk,
    Scene,
    SourceReference,
    TakeResult,
)
from char_lab_session_viewer.commands import (
    PartialRehearsalState,
    commit_actor_rehearsal_result,
    generate_post_read_instruction,
    generate_pre_read_query,
    retrieve_rehearsal_fragments,
    run_full_rehearsal,
    run_take,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _actors() -> list[ActorConfig]:
    return [
        ActorConfig(
            actor_id="actor-a",
            character_name="Fekla",
            based_on_character="Olenka",
            source_corpus_id="chekhov",
        ),
        ActorConfig(
            actor_id="actor-b",
            character_name="Papa",
            based_on_character="Holmes",
            source_corpus_id="doyle",
        ),
    ]


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="draft",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=_actors(),
        default_max_turns=2,
        rehearsal_top_k=3,
        rehearsal_evidence_category_count=1,
    )


def _query(actor: ActorConfig) -> RehearsalQuery:
    return RehearsalQuery(
        query_id=f"{actor.actor_id}-query",
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        scene_id="scene-a",
        items=[
            RehearsalQueryItem(
                selected_category="pressure",
                why_this_category="needed",
                query=f"{actor.based_on_character} pressure",
            )
        ],
        created_at="2026-06-03T00:00:00+00:00",
    )


def _chunks(actor: ActorConfig) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            corpus_id=actor.source_corpus_id,
            chunk_id="chunk-1",
            text="Source text.",
        )
    ]


def _instruction(actor: ActorConfig) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id=f"{actor.actor_id}-instruction",
        instruction="Use pressure.",
        supporting_sources=[
            SourceReference(
                actor_id=actor.actor_id,
                corpus_id=actor.source_corpus_id,
                chunk_id="chunk-1",
            )
        ],
        created_at="2026-06-03T00:00:00+00:00",
    )


class FakeRehearsalService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate_pre_read_query(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        evidence_category_count: int | None = None,
    ) -> RehearsalQuery:
        self.calls.append(("query", actor.actor_id))
        return _query(actor)

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: object | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(("retrieve", actor.actor_id))
        return _chunks(actor)

    async def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[RetrievedChunk],
    ) -> ActorRehearsalInstruction:
        self.calls.append(("post", actor.actor_id))
        return _instruction(actor)


class FakeTakeManager:
    async def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, object] | None = None,
        director_instruction: str = "",
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> TakeResult:
        entry = RecentDialogueEntry(
            dialogue_number=1,
            actor_id=actors[0].actor_id,
            character_name=actors[0].character_name,
            turn=ActorTurn(raw_reply="Raw", action="", line="Line."),
        )
        if on_turn is not None:
            on_turn(entry)
        return TakeResult(
            scene_id=scene.scene_id,
            max_turns=max_turns,
            recent_dialogue=[entry],
        )


def test_stage_commands_fill_partial_rehearsal_state(tmp_path: Path) -> None:
    service = FakeRehearsalService()
    session = _session()
    actor = session.actors[0]
    partial = PartialRehearsalState()

    partial = asyncio.run(generate_pre_read_query(service, session, actor, partial))
    partial = asyncio.run(retrieve_rehearsal_fragments(service, actor, partial, top_k=3))
    partial = asyncio.run(generate_post_read_instruction(service, session, actor, partial))

    assert partial.pre_read_query == _query(actor)
    assert partial.retrieved_chunks == _chunks(actor)
    assert partial.post_read_instruction == _instruction(actor)
    assert service.calls == [
        ("query", "actor-a"),
        ("retrieve", "actor-a"),
        ("post", "actor-a"),
    ]


def test_retrieve_requires_pre_read_query() -> None:
    with pytest.raises(ValueError, match="pre-read query is required"):
        asyncio.run(
            retrieve_rehearsal_fragments(
                FakeRehearsalService(),
                _actors()[0],
                PartialRehearsalState(),
                top_k=3,
            )
        )


def test_post_read_requires_retrieved_chunks(tmp_path: Path) -> None:
    actor = _actors()[0]
    partial = PartialRehearsalState(pre_read_query=_query(actor))

    with pytest.raises(ValueError, match="retrieved chunks are required"):
        asyncio.run(
            generate_post_read_instruction(
                FakeRehearsalService(),
                _session(),
                actor,
                partial,
            )
        )


def test_commit_actor_rehearsal_result_replaces_selected_actor_and_clears_take() -> None:
    session = _session()
    actor = session.actors[0]
    session.latest_director_instruction = "old"
    session.latest_take_result = TakeResult(scene_id="scene-a", max_turns=1)
    partial = PartialRehearsalState(
        pre_read_query=_query(actor),
        retrieved_chunks=_chunks(actor),
        post_read_instruction=_instruction(actor),
    )

    updated = commit_actor_rehearsal_result(session, actor.actor_id, partial)

    assert updated is not session
    assert len(updated.rehearsal_results) == 1
    assert updated.rehearsal_results[0].actor_id == "actor-a"
    assert updated.status == "draft"
    assert updated.latest_director_instruction == ""
    assert updated.latest_take_result is None


def test_commit_sets_ready_when_every_actor_has_result() -> None:
    session = _session()
    first = session.actors[0]
    second = session.actors[1]
    session = commit_actor_rehearsal_result(
        session,
        first.actor_id,
        PartialRehearsalState(
            pre_read_query=_query(first),
            retrieved_chunks=_chunks(first),
            post_read_instruction=_instruction(first),
        ),
    )

    updated = commit_actor_rehearsal_result(
        session,
        second.actor_id,
        PartialRehearsalState(
            pre_read_query=_query(second),
            retrieved_chunks=_chunks(second),
            post_read_instruction=_instruction(second),
        ),
    )

    assert updated.status == "ready"
    assert [result.actor_id for result in updated.rehearsal_results] == [
        "actor-a",
        "actor-b",
    ]


def test_commit_rejects_incomplete_partial_state() -> None:
    with pytest.raises(ValueError, match="post-read instruction is required"):
        commit_actor_rehearsal_result(
            _session(),
            "actor-a",
            PartialRehearsalState(
                pre_read_query=_query(_actors()[0]),
                retrieved_chunks=_chunks(_actors()[0]),
            ),
        )


def test_run_full_rehearsal_delegates_to_session_service(tmp_path: Path) -> None:
    session = _session()
    settings = _settings(tmp_path)

    updated = asyncio.run(
        run_full_rehearsal(
            session,
            settings,
            rehearsal_service=FakeRehearsalService(),
            take_manager=FakeTakeManager(),
        )
    )

    assert updated.status == "ready"
    assert len(updated.rehearsal_results) == 2


def test_run_take_delegates_to_session_service(tmp_path: Path) -> None:
    session = _session()
    for actor in session.actors:
        session = commit_actor_rehearsal_result(
            session,
            actor.actor_id,
            PartialRehearsalState(
                pre_read_query=_query(actor),
                retrieved_chunks=_chunks(actor),
                post_read_instruction=_instruction(actor),
            ),
        )
    events: list[RecentDialogueEntry] = []

    updated = asyncio.run(
        run_take(
            session,
            _settings(tmp_path),
            director_instruction="raise pressure",
            max_turns=1,
            on_turn=events.append,
            rehearsal_service=FakeRehearsalService(),
            take_manager=FakeTakeManager(),
        )
    )

    assert updated.status == "take_completed"
    assert updated.latest_director_instruction == "raise pressure"
    assert updated.latest_take_result is not None
    assert events == updated.latest_take_result.recent_dialogue
```

- [ ] **Step 2: Run command tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_commands.py -q
```

Expected: FAIL with missing `commands` module.

- [ ] **Step 3: Implement `commands.py`**

Create `char_lab_session_viewer/commands.py`:

```python
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from char_lab.config import Settings
from char_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    ActorRehearsalResult,
    CoreSession,
    RecentDialogueEntry,
    RehearsalQuery,
    RetrievedChunk,
)
from char_lab.services.actor import ActorService
from char_lab.services.rehearsal import RehearsalService
from char_lab.services.session import SessionService
from char_lab.services.take import TakeManager


@dataclass
class PartialRehearsalState:
    pre_read_query: RehearsalQuery | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    post_read_instruction: ActorRehearsalInstruction | None = None
    retrieval_top_k: int | None = None
    evidence_category_count: int | None = None
    error: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def actor_by_id(session: CoreSession, actor_id: str) -> ActorConfig:
    for actor in session.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"unknown actor_id: {actor_id}")


async def generate_pre_read_query(
    rehearsal_service: Any,
    session: CoreSession,
    actor: ActorConfig,
    partial: PartialRehearsalState,
) -> PartialRehearsalState:
    evidence_count = session.rehearsal_evidence_category_count
    query = await rehearsal_service.generate_pre_read_query(
        actor,
        session.scene,
        evidence_category_count=evidence_count,
    )
    return PartialRehearsalState(
        pre_read_query=query,
        evidence_category_count=evidence_count or len(query.items),
    )


async def retrieve_rehearsal_fragments(
    rehearsal_service: Any,
    actor: ActorConfig,
    partial: PartialRehearsalState,
    *,
    top_k: int | None,
) -> PartialRehearsalState:
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before retrieval")
    chunks = await rehearsal_service.retrieve_rehearsal_fragments(
        actor,
        partial.pre_read_query,
        top_k=top_k,
    )
    return PartialRehearsalState(
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=chunks,
        retrieval_top_k=top_k or len(chunks),
        evidence_category_count=partial.evidence_category_count,
    )


async def generate_post_read_instruction(
    rehearsal_service: Any,
    session: CoreSession,
    actor: ActorConfig,
    partial: PartialRehearsalState,
) -> PartialRehearsalState:
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before post-read instruction")
    if not partial.retrieved_chunks:
        raise ValueError("retrieved chunks are required before post-read instruction")
    instruction = await rehearsal_service.generate_post_read_instruction(
        actor,
        session.scene,
        partial.retrieved_chunks,
    )
    return PartialRehearsalState(
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=partial.retrieved_chunks,
        post_read_instruction=instruction,
        retrieval_top_k=partial.retrieval_top_k,
        evidence_category_count=partial.evidence_category_count,
    )


def commit_actor_rehearsal_result(
    session: CoreSession,
    actor_id: str,
    partial: PartialRehearsalState,
) -> CoreSession:
    actor = actor_by_id(session, actor_id)
    if partial.pre_read_query is None:
        raise ValueError("pre-read query is required before commit")
    if not partial.retrieved_chunks:
        raise ValueError("retrieved chunks are required before commit")
    if partial.post_read_instruction is None:
        raise ValueError("post-read instruction is required before commit")

    new_result = ActorRehearsalResult(
        actor_id=actor.actor_id,
        source_corpus_id=actor.source_corpus_id,
        status="complete",
        retrieval_top_k=partial.retrieval_top_k
        or session.rehearsal_top_k
        or len(partial.retrieved_chunks),
        evidence_category_count=partial.evidence_category_count
        or session.rehearsal_evidence_category_count
        or len(partial.pre_read_query.items),
        pre_read_query=partial.pre_read_query,
        retrieved_chunks=partial.retrieved_chunks,
        post_read_instruction=partial.post_read_instruction,
    )
    remaining = [
        result for result in session.rehearsal_results if result.actor_id != actor_id
    ]
    actor_order = {actor.actor_id: index for index, actor in enumerate(session.actors)}
    results = sorted(
        [*remaining, new_result],
        key=lambda result: actor_order.get(result.actor_id, len(actor_order)),
    )
    status = "ready" if len(results) == len(session.actors) else session.status
    if len(results) != len(session.actors):
        status = "draft"
    return session.model_copy(
        update={
            "rehearsal_results": results,
            "status": status,
            "latest_take_result": None,
            "latest_director_instruction": "",
            "updated_at": _utc_now(),
        },
        deep=True,
    )


async def run_full_rehearsal(
    session: CoreSession,
    settings: Settings,
    *,
    rehearsal_service: Any | None = None,
    take_manager: Any | None = None,
) -> CoreSession:
    service = SessionService(
        settings=settings,
        rehearsal_service=rehearsal_service,
        take_manager=take_manager,
    )
    return await service.start_rehearsal(session.model_copy(deep=True))


async def run_take(
    session: CoreSession,
    settings: Settings,
    *,
    director_instruction: str,
    max_turns: int | None,
    on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    rehearsal_service: Any | None = None,
    take_manager: Any | None = None,
) -> CoreSession:
    service = SessionService(
        settings=settings,
        rehearsal_service=rehearsal_service,
        take_manager=take_manager
        if take_manager is not None
        else TakeManager(actor_service=ActorService(settings=settings)),
    )
    return await service.run_take(
        session.model_copy(deep=True),
        director_instruction=director_instruction,
        max_turns=max_turns,
        on_turn=on_turn,
    )


def build_rehearsal_service(settings: Settings) -> RehearsalService:
    return RehearsalService(settings=settings)
```

- [ ] **Step 4: Run command tests**

Run:

```powershell
pytest tests/session_viewer/test_commands.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```powershell
git add char_lab_session_viewer/commands.py tests/session_viewer/test_commands.py
git commit -m "Add session viewer runtime commands"
```

---

### Task 5: Editor Adapter And Pure Components

**Files:**
- Create: `char_lab_session_viewer/editor_adapter.py`
- Create: `char_lab_session_viewer/components.py`
- Modify: `requirements.txt`
- Test: `tests/session_viewer/test_editor_adapter.py`
- Test: `tests/session_viewer/test_components.py`

- [ ] **Step 1: Write failing editor adapter tests**

Create `tests/session_viewer/test_editor_adapter.py`:

```python
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from char_lab_session_viewer.editor_adapter import json_editor


class FakeStreamlit:
    def __init__(self) -> None:
        self.text_area_calls: list[dict[str, Any]] = []
        self.warning_messages: list[str] = []

    def text_area(self, label: str, value: str, key: str, height: int) -> str:
        self.text_area_calls.append(
            {"label": label, "value": value, "key": key, "height": height}
        )
        return value + "\nchanged"

    def warning(self, message: str) -> None:
        self.warning_messages.append(message)


def test_json_editor_falls_back_to_text_area_without_code_editor(monkeypatch) -> None:
    fake_st = FakeStreamlit()

    def missing_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr("char_lab_session_viewer.editor_adapter.import_module", missing_import)

    result = json_editor(
        fake_st,
        label="Session JSON",
        value="{}",
        key="session-json",
        height=500,
    )

    assert result == "{}\nchanged"
    assert fake_st.text_area_calls == [
        {
            "label": "Session JSON",
            "value": "{}",
            "key": "session-json",
            "height": 500,
        }
    ]
    assert fake_st.warning_messages == []


def test_json_editor_uses_code_editor_when_available(monkeypatch) -> None:
    fake_st = FakeStreamlit()
    calls: list[dict[str, Any]] = []

    def fake_code_editor(value: str, **kwargs: Any) -> dict[str, str]:
        calls.append({"value": value, **kwargs})
        return {"text": '{"ok": true}'}

    module = SimpleNamespace(code_editor=fake_code_editor)
    monkeypatch.setattr(
        "char_lab_session_viewer.editor_adapter.import_module",
        lambda name: module,
    )

    result = json_editor(
        fake_st,
        label="Session JSON",
        value="{}",
        key="session-json",
        height=500,
    )

    assert result == '{"ok": true}'
    assert calls[0]["value"] == "{}"
    assert calls[0]["lang"] == "json"
    assert calls[0]["key"] == "session-json"
    assert calls[0]["height"] == 500
    assert fake_st.text_area_calls == []
```

- [ ] **Step 2: Write failing component tests**

Create `tests/session_viewer/test_components.py`:

```python
from __future__ import annotations

import json

from char_lab.models import (
    ActorConfig,
    ActorTurn,
    CoreSession,
    RecentDialogueEntry,
    Scene,
    TakeResult,
)
from char_lab_session_viewer.components import (
    dialogue_html,
    json_display_text,
    session_status_items,
)


def _session() -> CoreSession:
    return CoreSession(
        session_id="session-a",
        status="take_completed",
        scene=Scene(scene_id="scene-a", description="A room."),
        actors=[
            ActorConfig(
                actor_id="actor-a",
                character_name="Fekla",
                based_on_character="Olenka",
                source_corpus_id="chekhov",
            )
        ],
        rehearsal_results=[],
        latest_take_result=TakeResult(
            scene_id="scene-a",
            max_turns=1,
            recent_dialogue=[
                RecentDialogueEntry(
                    dialogue_number=1,
                    actor_id="actor-a",
                    character_name="Fekla",
                    turn=ActorTurn(raw_reply="Raw", action="looks away", line="Line."),
                )
            ],
        ),
    )


def test_session_status_items_counts_runtime_state() -> None:
    items = session_status_items(_session(), settings_status="settings applied")

    assert items == {
        "session_id": "session-a",
        "status": "take_completed",
        "actor_count": "1",
        "rehearsal_result_count": "0",
        "latest_take_turn_count": "1",
        "settings": "settings applied",
    }


def test_dialogue_html_renders_latest_take_only() -> None:
    html = dialogue_html(_session())

    assert 'class="session-viewer-dialogue"' in html
    assert "#1" in html
    assert "Fekla" in html
    assert "looks away" in html
    assert "Line." in html


def test_dialogue_html_empty_state() -> None:
    session = _session()
    session.latest_take_result = None

    assert "No take result." in dialogue_html(session)


def test_json_display_text_is_pretty_json() -> None:
    text = json_display_text({"b": 2, "a": 1})

    assert json.loads(text) == {"a": 1, "b": 2}
    assert text.endswith("\n")
```

- [ ] **Step 3: Run adapter and component tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_editor_adapter.py tests/session_viewer/test_components.py -q
```

Expected: FAIL with missing `editor_adapter` and `components` modules.

- [ ] **Step 4: Add the editor dependency**

Modify `requirements.txt` by adding this line after `streamlit`:

```text
streamlit-code-editor
```

- [ ] **Step 5: Implement `editor_adapter.py`**

Create `char_lab_session_viewer/editor_adapter.py`:

```python
from __future__ import annotations

from importlib import import_module
from typing import Any


def json_editor(
    st_module: Any,
    *,
    label: str,
    value: str,
    key: str,
    height: int,
) -> str:
    try:
        module = import_module("code_editor")
    except ImportError:
        return st_module.text_area(label, value=value, key=key, height=height)

    try:
        response = module.code_editor(
            value,
            lang="json",
            key=key,
            height=height,
            allow_reset=True,
        )
    except Exception as exc:
        st_module.warning(f"JSON editor failed to load; using textarea. {exc}")
        return st_module.text_area(label, value=value, key=key, height=height)

    if isinstance(response, dict):
        text = response.get("text")
        if isinstance(text, str):
            return text
    return value
```

- [ ] **Step 6: Implement pure helpers in `components.py`**

Create `char_lab_session_viewer/components.py`:

```python
from __future__ import annotations

from html import escape
import json
from typing import Any

from char_lab.models import CoreSession


def json_display_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n"


def session_status_items(
    session: CoreSession,
    *,
    settings_status: str,
) -> dict[str, str]:
    latest_turn_count = (
        len(session.latest_take_result.recent_dialogue)
        if session.latest_take_result is not None
        else 0
    )
    return {
        "session_id": session.session_id,
        "status": session.status,
        "actor_count": str(len(session.actors)),
        "rehearsal_result_count": str(len(session.rehearsal_results)),
        "latest_take_turn_count": str(latest_turn_count),
        "settings": settings_status,
    }


def dialogue_html(session: CoreSession) -> str:
    entries = (
        session.latest_take_result.recent_dialogue
        if session.latest_take_result is not None
        else []
    )
    if not entries:
        return (
            '<div class="session-viewer-dialogue">'
            '<div class="session-viewer-empty">No take result.</div>'
            "</div>"
        )
    rows: list[str] = []
    for entry in entries:
        action = (
            f'<div class="session-viewer-action">{escape(entry.turn.action)}</div>'
            if entry.turn.action
            else ""
        )
        rows.append(
            '<div class="session-viewer-turn">'
            f'<div class="session-viewer-meta">#{entry.dialogue_number} '
            f'&middot; {escape(entry.character_name)}</div>'
            f"{action}"
            f'<div class="session-viewer-line">{escape(entry.turn.line)}</div>'
            "</div>"
        )
    return f'<div class="session-viewer-dialogue">{"".join(rows)}</div>'
```

- [ ] **Step 7: Run adapter and component tests**

Run:

```powershell
pytest tests/session_viewer/test_editor_adapter.py tests/session_viewer/test_components.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit**

Run:

```powershell
git add requirements.txt char_lab_session_viewer/editor_adapter.py char_lab_session_viewer/components.py tests/session_viewer/test_editor_adapter.py tests/session_viewer/test_components.py
git commit -m "Add session viewer JSON editor adapter"
```

---

### Task 6: Viewer State And Settings Panel

**Files:**
- Create: `char_lab_session_viewer/state.py`
- Create: `char_lab_session_viewer/settings_panel.py`
- Test: `tests/session_viewer/test_state.py`

- [ ] **Step 1: Write failing state tests**

Create `tests/session_viewer/test_state.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from char_lab.config import Settings
from char_lab.models import CoreSession, Scene
from char_lab_session_viewer.commands import PartialRehearsalState
from char_lab_session_viewer.state import (
    active_session,
    actor_partial,
    initialize_viewer_state,
    namespace_key,
    replace_active_session,
    set_status,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, runs_dir=tmp_path / "runs")


def _session(session_id: str) -> CoreSession:
    return CoreSession(
        session_id=session_id,
        scene=Scene(scene_id="scene", description=""),
        actors=[],
    )


def test_namespace_key_keeps_multiple_pages_separate() -> None:
    assert namespace_key("viewer", "session") == "viewer:session"


def test_initialize_viewer_state_sets_defaults(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    settings = _settings(tmp_path)

    initialize_viewer_state(session_state, settings, "viewer")

    assert active_session(session_state, "viewer").session_id == "session-viewer-draft"
    assert session_state["viewer:settings"] == settings
    assert session_state["viewer:last_status"] == ""
    assert session_state["viewer:last_error"] == ""
    assert "session-viewer-draft" in session_state["viewer:session_json"]


def test_replace_active_session_refreshes_json_editor(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")

    replace_active_session(session_state, "viewer", _session("new-session"))

    assert active_session(session_state, "viewer").session_id == "new-session"
    assert '"session_id": "new-session"' in session_state["viewer:session_json"]


def test_actor_partial_returns_stable_partial_state(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")

    first = actor_partial(session_state, "viewer", "actor-a")
    first.error = "failed"
    second = actor_partial(session_state, "viewer", "actor-a")

    assert isinstance(first, PartialRehearsalState)
    assert second.error == "failed"


def test_set_status_clears_error_when_status_is_set(tmp_path: Path) -> None:
    session_state: dict[str, Any] = {}
    initialize_viewer_state(session_state, _settings(tmp_path), "viewer")
    session_state["viewer:last_error"] = "old"

    set_status(session_state, "viewer", "Saved.")

    assert session_state["viewer:last_status"] == "Saved."
    assert session_state["viewer:last_error"] == ""
```

- [ ] **Step 2: Run state tests to verify they fail**

Run:

```powershell
pytest tests/session_viewer/test_state.py -q
```

Expected: FAIL with missing `state` module.

- [ ] **Step 3: Implement `state.py`**

Create `char_lab_session_viewer/state.py`:

```python
from __future__ import annotations

from typing import Any

from char_lab.config import Settings
from char_lab.models import CoreSession
from char_lab_session_viewer.commands import PartialRehearsalState
from char_lab_session_viewer.session_editor import make_draft_session, session_to_json_text
from char_lab_session_viewer.settings_io import (
    load_raw_settings_payload,
    settings_payload_to_json_text,
)


SESSION_KEY = "session"
SESSION_JSON_KEY = "session_json"
SETTINGS_KEY = "settings"
SETTINGS_JSON_KEY = "settings_json"
PARTIALS_KEY = "partials"
LAST_STATUS_KEY = "last_status"
LAST_ERROR_KEY = "last_error"
DIRECTOR_INSTRUCTION_KEY = "director_instruction"
MAX_TURNS_KEY = "max_turns"
SELECTED_ACTOR_KEY = "selected_actor"
SETTINGS_STATUS_KEY = "settings_status"


def namespace_key(namespace: str, key: str) -> str:
    return f"{namespace}:{key}"


def initialize_viewer_state(
    session_state: dict[str, Any],
    settings: Settings,
    namespace: str,
) -> None:
    session = make_draft_session()
    session_state.setdefault(namespace_key(namespace, SESSION_KEY), session)
    session_state.setdefault(
        namespace_key(namespace, SESSION_JSON_KEY),
        session_to_json_text(session),
    )
    session_state.setdefault(namespace_key(namespace, SETTINGS_KEY), settings)
    raw_settings = load_raw_settings_payload(settings.project_root)
    session_state.setdefault(
        namespace_key(namespace, SETTINGS_JSON_KEY),
        settings_payload_to_json_text(raw_settings),
    )
    session_state.setdefault(namespace_key(namespace, PARTIALS_KEY), {})
    session_state.setdefault(namespace_key(namespace, LAST_STATUS_KEY), "")
    session_state.setdefault(namespace_key(namespace, LAST_ERROR_KEY), "")
    session_state.setdefault(namespace_key(namespace, DIRECTOR_INSTRUCTION_KEY), "")
    session_state.setdefault(namespace_key(namespace, MAX_TURNS_KEY), 1)
    session_state.setdefault(namespace_key(namespace, SELECTED_ACTOR_KEY), "")
    session_state.setdefault(
        namespace_key(namespace, SETTINGS_STATUS_KEY),
        "settings loaded",
    )


def active_session(session_state: dict[str, Any], namespace: str) -> CoreSession:
    value = session_state[namespace_key(namespace, SESSION_KEY)]
    if not isinstance(value, CoreSession):
        raise TypeError("viewer active session state is not a CoreSession")
    return value


def active_settings(session_state: dict[str, Any], namespace: str) -> Settings:
    value = session_state[namespace_key(namespace, SETTINGS_KEY)]
    if not isinstance(value, Settings):
        raise TypeError("viewer settings state is not Settings")
    return value


def replace_active_session(
    session_state: dict[str, Any],
    namespace: str,
    session: CoreSession,
) -> None:
    copied = session.model_copy(deep=True)
    session_state[namespace_key(namespace, SESSION_KEY)] = copied
    session_state[namespace_key(namespace, SESSION_JSON_KEY)] = session_to_json_text(
        copied
    )


def actor_partial(
    session_state: dict[str, Any],
    namespace: str,
    actor_id: str,
) -> PartialRehearsalState:
    partials = session_state.setdefault(namespace_key(namespace, PARTIALS_KEY), {})
    if not isinstance(partials, dict):
        raise TypeError("viewer partial rehearsal state is not a dictionary")
    value = partials.setdefault(actor_id, PartialRehearsalState())
    if not isinstance(value, PartialRehearsalState):
        raise TypeError("viewer actor partial state is invalid")
    return value


def set_status(session_state: dict[str, Any], namespace: str, message: str) -> None:
    session_state[namespace_key(namespace, LAST_STATUS_KEY)] = message
    session_state[namespace_key(namespace, LAST_ERROR_KEY)] = ""


def set_error(session_state: dict[str, Any], namespace: str, message: str) -> None:
    session_state[namespace_key(namespace, LAST_ERROR_KEY)] = message
```

- [ ] **Step 4: Add `settings_panel.py`**

Create `char_lab_session_viewer/settings_panel.py`:

```python
from __future__ import annotations

from typing import Any

import streamlit as st

from char_lab_session_viewer import state
from char_lab_session_viewer.editor_adapter import json_editor
from char_lab_session_viewer.settings_io import (
    SettingsJsonError,
    effective_settings_json,
    load_raw_settings_payload,
    payload_to_settings,
    settings_payload_to_json_text,
    write_settings_payload,
)


def render_settings_panel(session_state: dict[str, Any], namespace: str) -> None:
    settings = state.active_settings(session_state, namespace)
    st.subheader("Settings")
    st.caption("Effective settings")
    st.code(effective_settings_json(settings), language="json")
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    session_state[editor_key] = json_editor(
        st,
        label="settings.json",
        value=str(session_state.get(editor_key, "{}")),
        key=editor_key,
        height=360,
    )
    col_apply, col_save, col_reload = st.columns(3)
    with col_apply:
        if st.button("Apply settings JSON", key=state.namespace_key(namespace, "apply_settings")):
            _apply_settings(session_state, namespace)
    with col_save:
        if st.button("Save settings.json", key=state.namespace_key(namespace, "save_settings")):
            _save_settings(session_state, namespace)
    with col_reload:
        if st.button("Reload settings from disk", key=state.namespace_key(namespace, "reload_settings")):
            raw = load_raw_settings_payload(settings.project_root)
            session_state[editor_key] = settings_payload_to_json_text(raw)
            state.set_status(session_state, namespace, "Settings reloaded from disk.")


def _apply_settings(session_state: dict[str, Any], namespace: str) -> None:
    import json

    settings = state.active_settings(session_state, namespace)
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    try:
        payload = json.loads(str(session_state.get(editor_key, "{}") or "{}"))
        if not isinstance(payload, dict):
            raise SettingsJsonError("settings JSON must be a JSON object")
        applied = payload_to_settings(settings.project_root, payload)
    except (json.JSONDecodeError, SettingsJsonError) as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    session_state[state.namespace_key(namespace, state.SETTINGS_KEY)] = applied
    session_state[state.namespace_key(namespace, state.SETTINGS_STATUS_KEY)] = "settings applied"
    state.set_status(session_state, namespace, "Settings applied.")


def _save_settings(session_state: dict[str, Any], namespace: str) -> None:
    import json

    settings = state.active_settings(session_state, namespace)
    editor_key = state.namespace_key(namespace, state.SETTINGS_JSON_KEY)
    try:
        payload = json.loads(str(session_state.get(editor_key, "{}") or "{}"))
        if not isinstance(payload, dict):
            raise SettingsJsonError("settings JSON must be a JSON object")
        path = write_settings_payload(settings.project_root, payload)
        applied = payload_to_settings(settings.project_root, payload)
    except (json.JSONDecodeError, SettingsJsonError) as exc:
        state.set_error(session_state, namespace, str(exc))
        return
    session_state[state.namespace_key(namespace, state.SETTINGS_KEY)] = applied
    session_state[state.namespace_key(namespace, state.SETTINGS_STATUS_KEY)] = "settings saved"
    state.set_status(session_state, namespace, f"Settings saved to {path}.")
```

- [ ] **Step 5: Run state tests**

Run:

```powershell
pytest tests/session_viewer/test_state.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```powershell
git add char_lab_session_viewer/state.py char_lab_session_viewer/settings_panel.py tests/session_viewer/test_state.py
git commit -m "Add session viewer state and settings panel"
```

---

### Task 7: Reusable Session Page And App Entrypoint

**Files:**
- Create: `char_lab_session_viewer/session_page.py`
- Create: `char_lab_session_viewer/app.py`
- Test: `tests/session_viewer/test_session_page.py`

- [ ] **Step 1: Write failing session page tests**

Create `tests/session_viewer/test_session_page.py`:

```python
from __future__ import annotations

import inspect

from char_lab_session_viewer.session_page import render_session_page


def test_render_session_page_exposes_reusable_handoff_parameters() -> None:
    signature = inspect.signature(render_session_page)

    assert list(signature.parameters) == [
        "settings",
        "initial_session",
        "initial_session_json",
        "initial_session_path",
        "state_namespace",
    ]
    assert signature.parameters["state_namespace"].default == "char_lab_session_viewer"
```

- [ ] **Step 2: Run the session page test to verify it fails**

Run:

```powershell
pytest tests/session_viewer/test_session_page.py -q
```

Expected: FAIL with missing `session_page` module.

- [ ] **Step 3: Implement `session_page.py`**

Create `char_lab_session_viewer/session_page.py`:

```python
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import streamlit as st

from char_lab.config import Settings, load_settings
from char_lab.models import CoreSession
from char_lab_session_viewer import state
from char_lab_session_viewer.commands import (
    actor_by_id,
    build_rehearsal_service,
    commit_actor_rehearsal_result,
    generate_post_read_instruction,
    generate_pre_read_query,
    retrieve_rehearsal_fragments,
    run_full_rehearsal,
    run_take,
)
from char_lab_session_viewer.components import (
    dialogue_html,
    json_display_text,
    session_status_items,
)
from char_lab_session_viewer.editor_adapter import json_editor
from char_lab_session_viewer.handoff import HandoffError, resolve_initial_session
from char_lab_session_viewer.session_editor import (
    SessionJsonError,
    apply_session_json,
    make_draft_session,
)
from char_lab_session_viewer.session_io import (
    SessionFileError,
    list_session_files,
    load_session_file,
    save_session_file,
)
from char_lab_session_viewer.settings_panel import render_settings_panel


def render_session_page(
    *,
    settings: Settings | None = None,
    initial_session: CoreSession | None = None,
    initial_session_json: str | dict[str, object] | None = None,
    initial_session_path: Path | str | None = None,
    state_namespace: str = "char_lab_session_viewer",
) -> CoreSession | None:
    active_settings = settings or load_settings()
    state.initialize_viewer_state(st.session_state, active_settings, state_namespace)
    _apply_initial_handoff_once(
        state_namespace,
        initial_session=initial_session,
        initial_session_json=initial_session_json,
        initial_session_path=initial_session_path,
    )
    _render_status(state_namespace)
    _render_session_controls(state_namespace)
    left, right = st.columns([2, 1])
    with left:
        _render_session_editor(state_namespace)
        _render_runtime_commands(state_namespace)
    with right:
        render_settings_panel(st.session_state, state_namespace)
        _render_artifacts(state_namespace)
    _render_dialogue(state_namespace)
    return state.active_session(st.session_state, state_namespace)


def _apply_initial_handoff_once(
    namespace: str,
    *,
    initial_session: CoreSession | None,
    initial_session_json: str | dict[str, object] | None,
    initial_session_path: Path | str | None,
) -> None:
    key = state.namespace_key(namespace, "handoff_applied")
    if st.session_state.get(key):
        return
    try:
        resolved = resolve_initial_session(
            initial_session=initial_session,
            initial_session_json=initial_session_json,
            initial_session_path=initial_session_path,
        )
    except HandoffError as exc:
        state.set_error(st.session_state, namespace, str(exc))
        st.session_state[key] = True
        return
    if resolved is not None:
        state.replace_active_session(st.session_state, namespace, resolved)
    st.session_state[key] = True


def _render_status(namespace: str) -> None:
    session = state.active_session(st.session_state, namespace)
    settings_status = str(
        st.session_state.get(state.namespace_key(namespace, state.SETTINGS_STATUS_KEY), "")
    )
    items = session_status_items(session, settings_status=settings_status)
    st.title("Char Lab Session Viewer")
    st.caption(
        " | ".join(f"{label}: {value}" for label, value in items.items())
    )
    error = str(st.session_state.get(state.namespace_key(namespace, state.LAST_ERROR_KEY), ""))
    status = str(st.session_state.get(state.namespace_key(namespace, state.LAST_STATUS_KEY), ""))
    if error:
        st.error(error)
    elif status:
        st.success(status)


def _render_session_controls(namespace: str) -> None:
    settings = state.active_settings(st.session_state, namespace)
    col_new, col_load, col_load_path, col_save, col_save_path = st.columns(5)
    with col_new:
        if st.button("New draft session", key=state.namespace_key(namespace, "new_draft")):
            state.replace_active_session(st.session_state, namespace, make_draft_session())
            state.set_status(st.session_state, namespace, "New draft session created.")
    with col_load:
        paths = list_session_files(settings)
        labels = [""] + [str(path) for path in paths]
        selected = st.selectbox(
            "Load from runs/sessions",
            labels,
            key=state.namespace_key(namespace, "load_select"),
            format_func=lambda value: "Select session" if not value else Path(value).name,
        )
        if st.button("Load selected", key=state.namespace_key(namespace, "load_selected")) and selected:
            _load_path(namespace, selected)
    with col_load_path:
        load_path = st.text_input("Load from path", key=state.namespace_key(namespace, "load_path"))
        if st.button("Load path", key=state.namespace_key(namespace, "load_path_button")) and load_path:
            _load_path(namespace, load_path)
    with col_save:
        if st.button("Save to runs/sessions", key=state.namespace_key(namespace, "save_default")):
            session = state.active_session(st.session_state, namespace)
            path = save_session_file(session, settings=settings)
            state.set_status(st.session_state, namespace, f"Session saved to {path}.")
    with col_save_path:
        save_path = st.text_input("Save to path", key=state.namespace_key(namespace, "save_path"))
        if st.button("Save path", key=state.namespace_key(namespace, "save_path_button")) and save_path:
            session = state.active_session(st.session_state, namespace)
            path = save_session_file(session, path=save_path)
            state.set_status(st.session_state, namespace, f"Session saved to {path}.")


def _load_path(namespace: str, path: Path | str) -> None:
    try:
        session = load_session_file(path)
    except SessionFileError as exc:
        state.set_error(st.session_state, namespace, str(exc))
        return
    state.replace_active_session(st.session_state, namespace, session)
    state.set_status(st.session_state, namespace, f"Session loaded from {path}.")


def _render_session_editor(namespace: str) -> None:
    st.subheader("Session JSON")
    editor_key = state.namespace_key(namespace, state.SESSION_JSON_KEY)
    st.session_state[editor_key] = json_editor(
        st,
        label="CoreSession JSON",
        value=str(st.session_state.get(editor_key, "")),
        key=editor_key,
        height=620,
    )
    col_apply, col_reset = st.columns(2)
    with col_apply:
        if st.button("Apply session JSON", key=state.namespace_key(namespace, "apply_session")):
            try:
                session = apply_session_json(str(st.session_state.get(editor_key, "")))
            except SessionJsonError as exc:
                state.set_error(st.session_state, namespace, str(exc))
                return
            state.replace_active_session(st.session_state, namespace, session)
            state.set_status(st.session_state, namespace, "Session JSON applied.")
    with col_reset:
        if st.button("Reset editor from active session", key=state.namespace_key(namespace, "reset_session_json")):
            session = state.active_session(st.session_state, namespace)
            state.replace_active_session(st.session_state, namespace, session)
            state.set_status(st.session_state, namespace, "Session JSON reset.")


def _render_runtime_commands(namespace: str) -> None:
    st.subheader("Runtime commands")
    session = state.active_session(st.session_state, namespace)
    settings = state.active_settings(st.session_state, namespace)
    if st.button("Run full rehearsal", key=state.namespace_key(namespace, "full_rehearsal")):
        try:
            updated = asyncio.run(run_full_rehearsal(session, settings))
        except Exception as exc:
            state.set_error(st.session_state, namespace, str(exc))
            return
        state.replace_active_session(st.session_state, namespace, updated)
        state.set_status(st.session_state, namespace, "Full rehearsal completed.")

    actor_ids = [actor.actor_id for actor in session.actors]
    selected = st.selectbox(
        "Actor",
        actor_ids,
        key=state.namespace_key(namespace, state.SELECTED_ACTOR_KEY),
    ) if actor_ids else ""
    if selected:
        _render_stage_buttons(namespace, selected)

    st.text_area(
        "Director instruction",
        key=state.namespace_key(namespace, state.DIRECTOR_INSTRUCTION_KEY),
        height=90,
    )
    st.number_input(
        "Max turns",
        min_value=1,
        step=1,
        key=state.namespace_key(namespace, state.MAX_TURNS_KEY),
    )
    if st.button("Run take", key=state.namespace_key(namespace, "run_take")):
        try:
            updated = asyncio.run(
                run_take(
                    session,
                    settings,
                    director_instruction=str(
                        st.session_state.get(
                            state.namespace_key(namespace, state.DIRECTOR_INSTRUCTION_KEY),
                            "",
                        )
                    ),
                    max_turns=int(
                        st.session_state.get(
                            state.namespace_key(namespace, state.MAX_TURNS_KEY),
                            session.default_max_turns or 1,
                        )
                    ),
                )
            )
        except Exception as exc:
            state.set_error(st.session_state, namespace, str(exc))
            return
        state.replace_active_session(st.session_state, namespace, updated)
        state.set_status(st.session_state, namespace, "Take completed.")


def _render_stage_buttons(namespace: str, actor_id: str) -> None:
    session = state.active_session(st.session_state, namespace)
    settings = state.active_settings(st.session_state, namespace)
    actor = actor_by_id(session, actor_id)
    partial = state.actor_partial(st.session_state, namespace, actor_id)
    service = build_rehearsal_service(settings)
    col_pre, col_retrieve, col_post, col_commit = st.columns(4)
    with col_pre:
        if st.button("Generate pre-read query", key=state.namespace_key(namespace, f"pre_{actor_id}")):
            _run_stage(namespace, actor_id, generate_pre_read_query(service, session, actor, partial), "Pre-read query generated.")
    with col_retrieve:
        if st.button("Retrieve rehearsal fragments", key=state.namespace_key(namespace, f"retrieve_{actor_id}")):
            _run_stage(namespace, actor_id, retrieve_rehearsal_fragments(service, actor, partial, top_k=session.rehearsal_top_k), "Fragments retrieved.")
    with col_post:
        if st.button("Generate post-read instruction", key=state.namespace_key(namespace, f"post_{actor_id}")):
            _run_stage(namespace, actor_id, generate_post_read_instruction(service, session, actor, partial), "Post-read instruction generated.")
    with col_commit:
        if st.button("Commit actor rehearsal result", key=state.namespace_key(namespace, f"commit_{actor_id}")):
            try:
                updated = commit_actor_rehearsal_result(session, actor_id, partial)
            except Exception as exc:
                state.set_error(st.session_state, namespace, str(exc))
                return
            state.replace_active_session(st.session_state, namespace, updated)
            state.set_status(st.session_state, namespace, "Actor rehearsal result committed.")


def _run_stage(namespace: str, actor_id: str, awaitable: Any, message: str) -> None:
    try:
        partial = asyncio.run(awaitable)
    except Exception as exc:
        state.set_error(st.session_state, namespace, str(exc))
        return
    partials = st.session_state[state.namespace_key(namespace, state.PARTIALS_KEY)]
    partials[actor_id] = partial
    state.set_status(st.session_state, namespace, message)


def _render_artifacts(namespace: str) -> None:
    st.subheader("Rehearsal artifacts")
    session = state.active_session(st.session_state, namespace)
    selected = str(st.session_state.get(state.namespace_key(namespace, state.SELECTED_ACTOR_KEY), ""))
    if selected:
        partial = state.actor_partial(st.session_state, namespace, selected)
        st.caption("Partial stage artifacts")
        st.code(
            json_display_text(
                {
                    "pre_read_query": partial.pre_read_query.model_dump(mode="json")
                    if partial.pre_read_query is not None
                    else None,
                    "retrieved_chunks": [
                        chunk.model_dump(mode="json") for chunk in partial.retrieved_chunks
                    ],
                    "post_read_instruction": partial.post_read_instruction.model_dump(mode="json")
                    if partial.post_read_instruction is not None
                    else None,
                }
            ),
            language="json",
        )
    st.caption("Committed rehearsal results")
    st.code(
        json_display_text([result.model_dump(mode="json") for result in session.rehearsal_results]),
        language="json",
    )


def _render_dialogue(namespace: str) -> None:
    st.subheader("Dialogue")
    st.markdown(dialogue_html(state.active_session(st.session_state, namespace)), unsafe_allow_html=True)
```

- [ ] **Step 4: Implement `app.py`**

Create `char_lab_session_viewer/app.py`:

```python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from char_lab.config import load_settings
from char_lab.runtime_logging import add_log_level_argument, configure_runtime_logging
from char_lab_session_viewer.session_page import render_session_page


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    st.set_page_config(page_title="Char Lab Session Viewer", layout="wide")
    render_session_page(settings=load_settings())


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run session page tests**

Run:

```powershell
pytest tests/session_viewer/test_session_page.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```powershell
git add char_lab_session_viewer/session_page.py char_lab_session_viewer/app.py tests/session_viewer/test_session_page.py
git commit -m "Add reusable session viewer page"
```

---

### Task 8: Verification And Polish

**Files:**
- Modify only files created in Tasks 1-7 if checks find issues.

- [ ] **Step 1: Run focused session viewer tests**

Run:

```powershell
pytest tests/session_viewer -q
```

Expected: PASS.

- [ ] **Step 2: Run existing Streamlit tests**

Run:

```powershell
pytest tests/streamlit -q
```

Expected: PASS. The existing ProducerAgent UI package remains unaffected.

- [ ] **Step 3: Run all tests**

Run:

```powershell
pytest -q
```

Expected: PASS.

- [ ] **Step 4: Format**

Run:

```powershell
ruff format .
```

Expected: command completes and formats files.

- [ ] **Step 5: Lint**

Run:

```powershell
ruff check .
```

Expected: PASS. If ruff reports import sorting or line-length issues, fix only the affected files from this plan.

- [ ] **Step 6: Type check**

Run:

```powershell
pyright
```

Expected: PASS. If pyright reports Streamlit dynamic state typing issues, add local casts or helper functions in `state.py` rather than weakening project type settings.

- [ ] **Step 7: Manual Streamlit smoke check**

Run:

```powershell
streamlit run char_lab_session_viewer/app.py
```

Expected:

- page title is `Char Lab Session Viewer`;
- a draft `CoreSession` appears in the session JSON editor;
- settings effective JSON displays `openrouter_api_key` as `[present]` or `[missing]`;
- session JSON editor is syntax-highlighted when `streamlit-code-editor` loads;
- if the editor dependency fails locally, the page still shows a textarea;
- invalid session JSON shows an error and leaves the previous active session intact;
- `New draft session` refreshes the session JSON;
- loading a valid session JSON file updates status and dialogue;
- saving writes a JSON session file;
- existing `char_lab_streamlit/app.py` is still runnable separately.

- [ ] **Step 8: Commit verification fixes**

Run:

```powershell
git status --short
git add char_lab_session_viewer tests/session_viewer requirements.txt
git commit -m "Verify session viewer implementation"
```

Expected: create this commit only if Step 1-7 required fixes after the previous task commits. If the worktree is clean after Step 7, skip this commit.

---

## Self-Review Checklist

- Spec coverage:
  - Separate package: Tasks 1 and 7.
  - Reusable `session_page.py`: Task 7.
  - JSON-first session editor: Task 1 and Task 7.
  - User-friendly JSON editor and syntax highlighting: Task 5.
  - Session load/save by project folder and path: Task 2 and Task 7.
  - Full rehearsal and staged rehearsal controls: Task 4 and Task 7.
  - Partial rehearsal artifacts in UI state: Task 4 and Task 6.
  - Dialogue rendering from latest take: Task 5 and Task 7.
  - Settings viewer/editor with sanitized save: Task 3, Task 6, and Task 7.
  - Handoff from another page: Task 2 and Task 7.
  - No ProducerAgent dependency: no planned file imports `char_lab.services.producer`.
- Placeholder scan:
  - No placeholder markers or incomplete task descriptions are used.
  - Every code-producing step names exact files and includes the intended code block.
- Type consistency:
  - `CoreSession`, `Settings`, `PartialRehearsalState`, and state key names are defined before use.
  - Runtime command signatures used by `session_page.py` match `commands.py`.
  - Test imports match planned module paths.
