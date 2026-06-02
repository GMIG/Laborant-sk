# Test Organization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the flat `tests/` directory into package-mirrored folders without changing test behavior.

**Architecture:** Keep shared core tests at `tests/` root. Move corpus, LLM, service, Streamlit, and script tests into folders that mirror `char_lab/`, `char_lab_streamlit/`, and `scripts/`; do not split large files or extract shared fixtures in this phase.

**Tech Stack:** Python, pytest, Ruff, Pyright, PowerShell.

---

## File Structure

Create directories:

```text
tests/corpus/
tests/llm/
tests/services/
tests/streamlit/
tests/scripts/
```

Move files:

```text
tests/test_corpus_cleaner.py              -> tests/corpus/test_cleaner.py
tests/test_corpus_registry.py             -> tests/corpus/test_registry.py
tests/test_corpus_service.py              -> tests/corpus/test_service.py
tests/test_llm_client.py                  -> tests/llm/test_client.py
tests/test_actor_service.py               -> tests/services/test_actor.py
tests/test_take_manager.py                -> tests/services/test_take.py
tests/test_rehearsal.py                   -> tests/services/test_rehearsal.py
tests/test_session_service.py             -> tests/services/test_session.py
tests/test_producer_agent.py              -> tests/services/test_producer.py
tests/test_char_lab_app.py                -> tests/streamlit/test_app.py
tests/test_char_lab_components.py         -> tests/streamlit/test_components.py
tests/test_char_lab_session_builder.py    -> tests/streamlit/test_session_builder.py
tests/test_char_lab_state.py              -> tests/streamlit/test_state.py
tests/test_run_experiment.py              -> tests/scripts/test_run_experiment.py
tests/test_run_producer_agent.py          -> tests/scripts/test_run_producer_agent.py
tests/test_run_session.py                 -> tests/scripts/test_run_session.py
```

Leave in `tests/` root:

```text
tests/test_models.py
tests/test_config.py
tests/test_runtime_logging.py
tests/test_run_logger.py
tests/test_logging_controls.py
```

No production files should change.

---

### Task 1: Baseline And Path Inventory

**Files:**

- Read: `docs/superpowers/specs/2026-06-02-test-organization-design.md`
- Read: `pytest.ini`
- Read: `tests/*.py`

- [ ] **Step 1: Confirm clean working tree**

Run:

```powershell
git status --short
```

Expected: no output.

- [ ] **Step 2: Confirm pytest discovery config**

Run:

```powershell
Get-Content -LiteralPath 'pytest.ini'
```

Expected:

```ini
[pytest]
pythonpath = .
```

- [ ] **Step 3: Run baseline tests**

Run:

```powershell
pytest -q
```

Expected: all tests pass before files move.

---

### Task 2: Move Test Files

**Files:**

- Create: `tests/corpus/`
- Create: `tests/llm/`
- Create: `tests/services/`
- Create: `tests/streamlit/`
- Create: `tests/scripts/`
- Move: all files listed in the File Structure section.

- [ ] **Step 1: Create test folders**

Run:

```powershell
New-Item -ItemType Directory -Force -Path 'tests\corpus','tests\llm','tests\services','tests\streamlit','tests\scripts'
```

Expected: the five directories exist.

- [ ] **Step 2: Move corpus tests**

Run:

```powershell
Move-Item -LiteralPath 'tests\test_corpus_cleaner.py' -Destination 'tests\corpus\test_cleaner.py'
Move-Item -LiteralPath 'tests\test_corpus_registry.py' -Destination 'tests\corpus\test_registry.py'
Move-Item -LiteralPath 'tests\test_corpus_service.py' -Destination 'tests\corpus\test_service.py'
```

Expected: the three corpus test files exist under `tests/corpus/`.

- [ ] **Step 3: Move LLM test**

Run:

```powershell
Move-Item -LiteralPath 'tests\test_llm_client.py' -Destination 'tests\llm\test_client.py'
```

Expected: `tests/llm/test_client.py` exists.

- [ ] **Step 4: Move service tests**

Run:

```powershell
Move-Item -LiteralPath 'tests\test_actor_service.py' -Destination 'tests\services\test_actor.py'
Move-Item -LiteralPath 'tests\test_take_manager.py' -Destination 'tests\services\test_take.py'
Move-Item -LiteralPath 'tests\test_rehearsal.py' -Destination 'tests\services\test_rehearsal.py'
Move-Item -LiteralPath 'tests\test_session_service.py' -Destination 'tests\services\test_session.py'
Move-Item -LiteralPath 'tests\test_producer_agent.py' -Destination 'tests\services\test_producer.py'
```

Expected: the five service test files exist under `tests/services/`.

- [ ] **Step 5: Move Streamlit tests**

Run:

```powershell
Move-Item -LiteralPath 'tests\test_char_lab_app.py' -Destination 'tests\streamlit\test_app.py'
Move-Item -LiteralPath 'tests\test_char_lab_components.py' -Destination 'tests\streamlit\test_components.py'
Move-Item -LiteralPath 'tests\test_char_lab_session_builder.py' -Destination 'tests\streamlit\test_session_builder.py'
Move-Item -LiteralPath 'tests\test_char_lab_state.py' -Destination 'tests\streamlit\test_state.py'
```

Expected: the four Streamlit test files exist under `tests/streamlit/`.

- [ ] **Step 6: Move script tests**

Run:

```powershell
Move-Item -LiteralPath 'tests\test_run_experiment.py' -Destination 'tests\scripts\test_run_experiment.py'
Move-Item -LiteralPath 'tests\test_run_producer_agent.py' -Destination 'tests\scripts\test_run_producer_agent.py'
Move-Item -LiteralPath 'tests\test_run_session.py' -Destination 'tests\scripts\test_run_session.py'
```

Expected: the three script test files exist under `tests/scripts/`.

- [ ] **Step 7: Confirm final test tree**

Run:

```powershell
rg --files tests | Sort-Object
```

Expected output includes:

```text
tests\corpus\test_cleaner.py
tests\corpus\test_registry.py
tests\corpus\test_service.py
tests\llm\test_client.py
tests\services\test_actor.py
tests\services\test_producer.py
tests\services\test_rehearsal.py
tests\services\test_session.py
tests\services\test_take.py
tests\scripts\test_run_experiment.py
tests\scripts\test_run_producer_agent.py
tests\scripts\test_run_session.py
tests\streamlit\test_app.py
tests\streamlit\test_components.py
tests\streamlit\test_session_builder.py
tests\streamlit\test_state.py
tests\test_config.py
tests\test_logging_controls.py
tests\test_models.py
tests\test_run_logger.py
tests\test_runtime_logging.py
```

---

### Task 3: Search For Stale Test Paths

**Files:**

- Modify only files identified by the searches below.

- [ ] **Step 1: Search current code/docs for old test filenames**

Run:

```powershell
rg -n "tests/test_(actor_service|take_manager|rehearsal|session_service|producer_agent|corpus_cleaner|corpus_registry|corpus_service|llm_client|char_lab_app|char_lab_components|char_lab_session_builder|char_lab_state|run_experiment|run_producer_agent|run_session)\.py" . --glob '!docs/superpowers/plans/2026-06-02-test-organization.md' --glob '!docs/superpowers/specs/2026-06-02-test-organization-design.md'
```

Expected: no output from current project-facing docs or code. Output from old historical plans/specs may be ignored if the path is historical context.

- [ ] **Step 2: Search current tests for relative imports from moved tests**

Run:

```powershell
rg -n "from tests\.|import tests\.|test_actor_service|test_take_manager|test_session_service|test_producer_agent|test_corpus_service|test_llm_client|test_char_lab_" tests
```

Expected: no imports from old test modules. Function names that include old service names are acceptable when they describe behavior.

- [ ] **Step 3: Update only active path references if found**

If Step 1 finds a current project-facing reference, replace it with the new path. Example replacements:

```text
tests/test_rehearsal.py -> tests/services/test_rehearsal.py
tests/test_run_experiment.py -> tests/scripts/test_run_experiment.py
tests/test_char_lab_state.py -> tests/streamlit/test_state.py
```

Expected: no production code behavior changes.

---

### Task 4: Verify Formatting, Tests, Lint, And Types

**Files:**

- Verify: all moved tests and docs.

- [ ] **Step 1: Run Ruff formatter**

Run:

```powershell
ruff format .
```

Expected: formatter completes successfully.

- [ ] **Step 2: Run tests**

Run:

```powershell
pytest -q
```

Expected: all tests pass.

- [ ] **Step 3: Run lint**

Run:

```powershell
ruff check .
```

Expected: no lint errors.

- [ ] **Step 4: Run type check**

Run:

```powershell
pyright
```

Expected: `0 errors`.

---

### Task 5: Review And Commit

**Files:**

- Commit: moved files under `tests/`
- Commit: current docs only if path references were intentionally updated.

- [ ] **Step 1: Review status**

Run:

```powershell
git status --short
```

Expected: `R` or delete/add pairs for moved test files, and no production code changes.

- [ ] **Step 2: Review staged diff after staging**

Run:

```powershell
git add -- tests
git diff --cached --stat
git diff --cached --name-status
```

Expected: staged changes are test file moves and any intentional current-doc path updates.

- [ ] **Step 3: Commit**

Run:

```powershell
git commit -m "Organize tests by package area"
```

Expected: one commit records the test organization refactor.

---

## Self-Review

Spec coverage:

- Package-mirrored folders are created in Task 2.
- Root shared tests remain unmoved in Task 2.
- No fixture extraction or large-file splitting is included.
- Stale path search is included in Task 3.
- Normal verification workflow is included in Task 4.

Marker scan:

- The plan contains no incomplete-work markers or unspecified implementation steps.

Path consistency:

- Corpus tests move to `tests/corpus/`.
- LLM tests move to `tests/llm/`.
- Service tests move to `tests/services/`.
- Streamlit tests move to `tests/streamlit/`.
- Script tests move to `tests/scripts/`.
