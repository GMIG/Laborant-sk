# Char Lab Package Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the core package from `storylab.rag_lab` to `char_lab`, regroup modules into the approved layout, update imports and docs, and preserve behavior.

**Architecture:** Keep shared primitives at the `char_lab` root, split corpus internals into `char_lab/corpus/`, move LLM client construction into `char_lab/llm/`, and place runtime workflow services in `char_lab/services/`. Keep `char_lab_streamlit/` as the UI package and `scripts/` as thin CLI entrypoints.

**Tech Stack:** Python, Pydantic, LangChain, Streamlit, pytest, Ruff, Pyright, PowerShell.

---

## File Structure

Create:

- `char_lab/__init__.py`
- `char_lab/llm/__init__.py`
- `char_lab/corpus/__init__.py`
- `char_lab/services/__init__.py`

Move:

- `storylab/rag_lab/models.py` -> `char_lab/models.py`
- `storylab/rag_lab/config.py` -> `char_lab/config.py`
- `storylab/rag_lab/runtime_logging.py` -> `char_lab/runtime_logging.py`
- `storylab/rag_lab/async_limits.py` -> `char_lab/async_limits.py`
- `storylab/rag_lab/run_logger.py` -> `char_lab/run_logger.py`
- `storylab/rag_lab/llm_client.py` -> `char_lab/llm/client.py`
- `storylab/rag_lab/corpus_service.py` -> `char_lab/corpus/service.py`
- `storylab/rag_lab/corpus_registry.py` -> `char_lab/corpus/registry.py`
- `storylab/rag_lab/corpus_cleaner.py` -> `char_lab/corpus/cleaner.py`
- `storylab/rag_lab/embeddings.py` -> `char_lab/corpus/embeddings.py`
- `storylab/rag_lab/rehearsal.py` -> `char_lab/services/rehearsal.py`
- `storylab/rag_lab/actor_service.py` -> `char_lab/services/actor.py`
- `storylab/rag_lab/take_manager.py` -> `char_lab/services/take.py`
- `storylab/rag_lab/session_service.py` -> `char_lab/services/session.py`
- `storylab/rag_lab/producer_agent.py` -> `char_lab/services/producer.py`

Delete after moves:

- `storylab/rag_lab/__init__.py`
- `storylab/__init__.py`

Modify imports in:

- `char_lab/**/*.py`
- `scripts/*.py`
- `char_lab_streamlit/*.py`
- `tests/*.py`

Modify docs:

- `README.md`
- `AGENTS.MD`
- current package references in non-archived docs if verification finds stale package paths

Do not modify:

- `runs/**`
- `corpora/**`
- archived historical docs under `docs/archived/**`
- previous implementation plans/specs unless they are the active package-refactor spec or a current project-facing doc

Note: `storylab/rag_lab/run_logger.py` was omitted from the design tree but exists in the current code and is imported by tests and `scripts/run_experiment.py`. Move it to `char_lab/run_logger.py` as a root-level experiment artifact utility.

Phase 1 does not rename the `Settings.rag_runs_dir` property or its default `runs/rag_lab` path. That would change artifact paths and test expectations, so keep it as a separate follow-up decision.

---

### Task 1: Baseline And Worktree Guard

**Files:**

- Read: `docs/superpowers/specs/2026-06-02-char-lab-package-refactor-design.md`
- Read: `AGENTS.MD`
- Read: `README.md`

- [ ] **Step 1: Confirm the branch and dirty files**

Run:

```powershell
git branch --show-current
git status --short
```

Expected:

```text
async-first-corpus-runtime-refactor
```

There may be pre-existing dirty files such as:

```text
 M char_lab_streamlit/components.py
 M docs/uml-class-models.mmd
?? docs/project-overview-audit.md
?? runs/sessions/20260528T085559Z_char-lab-runtime-session_take.json
?? runs/sessions/20260528T114321Z_char-lab-runtime-session_ready.json
?? runs/sessions/new format.json
```

Do not revert or stage those pre-existing changes unless they are intentionally touched by this refactor. Use explicit `git add` paths throughout the plan.

- [ ] **Step 2: Read the approved spec**

Run:

```powershell
Get-Content -LiteralPath 'docs\superpowers\specs\2026-06-02-char-lab-package-refactor-design.md'
```

Expected: the spec states the selected structure with root shared primitives, `llm/`, `corpus/`, and `services/`, with Streamlit kept separate.

- [ ] **Step 3: Run baseline tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: tests pass before the package move. If baseline fails, record the failing tests and continue only if the failure is unrelated to package imports.

---

### Task 2: Move Core Package Files

**Files:**

- Create: `char_lab/__init__.py`
- Create: `char_lab/llm/__init__.py`
- Create: `char_lab/corpus/__init__.py`
- Create: `char_lab/services/__init__.py`
- Move all files listed in the File Structure section.
- Delete: `storylab/__init__.py`
- Delete: `storylab/rag_lab/__init__.py`

- [ ] **Step 1: Create the new package directories**

Run:

```powershell
New-Item -ItemType Directory -Force -Path 'char_lab','char_lab\llm','char_lab\corpus','char_lab\services'
```

Expected: the command creates the package directories or reports existing directories without failure.

- [ ] **Step 2: Add explicit package marker files**

Run:

```powershell
Set-Content -LiteralPath 'char_lab\__init__.py' -Value '"""Core Char Lab package."""' -Encoding UTF8
Set-Content -LiteralPath 'char_lab\llm\__init__.py' -Value '"""LLM client construction helpers for Char Lab."""' -Encoding UTF8
Set-Content -LiteralPath 'char_lab\corpus\__init__.py' -Value '"""Corpus ingestion and retrieval components for Char Lab."""' -Encoding UTF8
Set-Content -LiteralPath 'char_lab\services\__init__.py' -Value '"""Runtime workflow services for Char Lab."""' -Encoding UTF8
```

Expected: all four `__init__.py` files contain one module docstring.

- [ ] **Step 3: Move root-level shared modules**

Run:

```powershell
Move-Item -LiteralPath 'storylab\rag_lab\models.py' -Destination 'char_lab\models.py'
Move-Item -LiteralPath 'storylab\rag_lab\config.py' -Destination 'char_lab\config.py'
Move-Item -LiteralPath 'storylab\rag_lab\runtime_logging.py' -Destination 'char_lab\runtime_logging.py'
Move-Item -LiteralPath 'storylab\rag_lab\async_limits.py' -Destination 'char_lab\async_limits.py'
Move-Item -LiteralPath 'storylab\rag_lab\run_logger.py' -Destination 'char_lab\run_logger.py'
```

Expected: the five files now exist under `char_lab/`.

- [ ] **Step 4: Move LLM module**

Run:

```powershell
Move-Item -LiteralPath 'storylab\rag_lab\llm_client.py' -Destination 'char_lab\llm\client.py'
```

Expected: `char_lab/llm/client.py` exists.

- [ ] **Step 5: Move corpus modules**

Run:

```powershell
Move-Item -LiteralPath 'storylab\rag_lab\corpus_service.py' -Destination 'char_lab\corpus\service.py'
Move-Item -LiteralPath 'storylab\rag_lab\corpus_registry.py' -Destination 'char_lab\corpus\registry.py'
Move-Item -LiteralPath 'storylab\rag_lab\corpus_cleaner.py' -Destination 'char_lab\corpus\cleaner.py'
Move-Item -LiteralPath 'storylab\rag_lab\embeddings.py' -Destination 'char_lab\corpus\embeddings.py'
```

Expected: all four corpus modules exist under `char_lab/corpus/`.

- [ ] **Step 6: Move workflow service modules**

Run:

```powershell
Move-Item -LiteralPath 'storylab\rag_lab\rehearsal.py' -Destination 'char_lab\services\rehearsal.py'
Move-Item -LiteralPath 'storylab\rag_lab\actor_service.py' -Destination 'char_lab\services\actor.py'
Move-Item -LiteralPath 'storylab\rag_lab\take_manager.py' -Destination 'char_lab\services\take.py'
Move-Item -LiteralPath 'storylab\rag_lab\session_service.py' -Destination 'char_lab\services\session.py'
Move-Item -LiteralPath 'storylab\rag_lab\producer_agent.py' -Destination 'char_lab\services\producer.py'
```

Expected: all five workflow modules exist under `char_lab/services/`.

- [ ] **Step 7: Remove old package marker files**

Run:

```powershell
Remove-Item -LiteralPath 'storylab\rag_lab\__init__.py'
Remove-Item -LiteralPath 'storylab\__init__.py'
```

Expected: no tracked Python files remain under `storylab/`.

- [ ] **Step 8: Confirm the moved layout**

Run:

```powershell
rg --files char_lab storylab
```

Expected output includes:

```text
char_lab\models.py
char_lab\config.py
char_lab\runtime_logging.py
char_lab\async_limits.py
char_lab\run_logger.py
char_lab\llm\client.py
char_lab\corpus\service.py
char_lab\corpus\registry.py
char_lab\corpus\cleaner.py
char_lab\corpus\embeddings.py
char_lab\services\rehearsal.py
char_lab\services\actor.py
char_lab\services\take.py
char_lab\services\session.py
char_lab\services\producer.py
```

Expected output does not include tracked files under `storylab/`.

---

### Task 3: Rewrite Python Imports And Logger Expectations

**Files:**

- Modify: `char_lab/**/*.py`
- Modify: `scripts/*.py`
- Modify: `char_lab_streamlit/*.py`
- Modify: `tests/*.py`

- [ ] **Step 1: Apply the exact import and logger string mapping**

Run this from the repository root:

```powershell
$replacementFiles = rg --files char_lab scripts char_lab_streamlit tests | Where-Object { $_ -like '*.py' }
$replacements = [ordered]@{
  'storylab.rag_lab.actor_service' = 'char_lab.services.actor'
  'storylab.rag_lab.async_limits' = 'char_lab.async_limits'
  'storylab.rag_lab.config' = 'char_lab.config'
  'storylab.rag_lab.corpus_cleaner' = 'char_lab.corpus.cleaner'
  'storylab.rag_lab.corpus_registry' = 'char_lab.corpus.registry'
  'storylab.rag_lab.corpus_service' = 'char_lab.corpus.service'
  'storylab.rag_lab.embeddings' = 'char_lab.corpus.embeddings'
  'storylab.rag_lab.llm_client' = 'char_lab.llm.client'
  'storylab.rag_lab.models' = 'char_lab.models'
  'storylab.rag_lab.producer_agent' = 'char_lab.services.producer'
  'storylab.rag_lab.rehearsal' = 'char_lab.services.rehearsal'
  'storylab.rag_lab.run_logger' = 'char_lab.run_logger'
  'storylab.rag_lab.runtime_logging' = 'char_lab.runtime_logging'
  'storylab.rag_lab.session_service' = 'char_lab.services.session'
  'storylab.rag_lab.take_manager' = 'char_lab.services.take'
}
foreach ($file in $replacementFiles) {
  $text = Get-Content -Raw -LiteralPath $file
  foreach ($pair in $replacements.GetEnumerator()) {
    $text = $text.Replace($pair.Key, $pair.Value)
  }
  Set-Content -LiteralPath $file -Value $text -NoNewline -Encoding UTF8
}
```

Expected: imports and caplog logger-name strings in Python files now point at `char_lab`.

- [ ] **Step 2: Check for stale Python imports**

Run:

```powershell
rg -n "storylab\.rag_lab|from storylab|import storylab" char_lab scripts char_lab_streamlit tests
```

Expected: no output.

- [ ] **Step 3: Check for old flat module names in Python imports**

Run:

```powershell
rg -n "char_lab\.(actor_service|corpus_service|corpus_registry|corpus_cleaner|embeddings|llm_client|producer_agent|rehearsal|session_service|take_manager)" char_lab scripts char_lab_streamlit tests
```

Expected: no output.

- [ ] **Step 4: Run import smoke checks**

Run:

```powershell
.\.venv\Scripts\python.exe -c "from char_lab.models import CoreSession; from char_lab.corpus.service import CorpusService; from char_lab.services.session import SessionService; from char_lab.services.producer import ProducerAgent; from char_lab.llm.client import build_actor_chat_model; print('imports ok')"
```

Expected:

```text
imports ok
```

- [ ] **Step 5: Run targeted import-dependent tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_models.py tests/test_config.py tests/test_llm_client.py tests/test_corpus_service.py tests/test_session_service.py tests/test_producer_agent.py -q
```

Expected: selected tests pass. If failures are only logger-name expectations, update expected strings from `storylab.rag_lab.*` to the corresponding `char_lab.*` module path and rerun the same command.

---

### Task 4: Update README And AGENTS Documentation

**Files:**

- Modify: `README.md`
- Modify: `AGENTS.MD`

- [ ] **Step 1: Add the package layout section to README**

In `README.md`, insert this section after the setup/settings discussion and before `## Char Lab Streamlit UI`:

```markdown
## Package Layout

The core runtime package is `char_lab/`.

- `char_lab/models.py` contains the shared Pydantic contracts.
- `char_lab/config.py`, `char_lab/runtime_logging.py`, `char_lab/async_limits.py`, and `char_lab/run_logger.py` contain shared settings, runtime, and artifact helpers.
- `char_lab/corpus/` owns corpus ingestion, cleaning, registry metadata, embeddings, vector-store access, and retrieval.
- `char_lab/llm/` owns model/client construction helpers.
- `char_lab/services/` owns rehearsal, actor turn generation, take sequencing, session lifecycle, and ProducerAgent orchestration.
- `char_lab_streamlit/` is the separate Streamlit UI package.
- `scripts/` contains thin CLI entrypoints.

Core modules must not import `char_lab_streamlit/`; UI code and scripts import the core package.
```

Expected: README describes the approved layout without adding new runtime behavior.

- [ ] **Step 2: Update README model-path reference**

Replace the existing sentence:

```markdown
Edit the relevant template values before running. The template objects use the same raw JSON shape as the Pydantic models in `storylab/rag_lab/models.py`; there are no separate `actor.json`, `scene.json`, or `llm_settings.json` sidecar files.
```

with:

```markdown
Edit the relevant template values before running. The template objects use the same raw JSON shape as the Pydantic models in `char_lab/models.py`; there are no separate `actor.json`, `scene.json`, or `llm_settings.json` sidecar files.
```

Expected: README no longer points users at the old package path.

- [ ] **Step 3: Add package boundary guidance to AGENTS**

In `AGENTS.MD`, insert this subsection under `## Architecture principles`, after `### UML Usage`:

```markdown
### Package layout

Core runtime code lives in `char_lab/`.

- `char_lab/models.py` owns shared Pydantic contracts and invariants.
- `char_lab/config.py`, `char_lab/runtime_logging.py`, `char_lab/async_limits.py`, and `char_lab/run_logger.py` are shared support modules.
- `char_lab/corpus/` owns corpus ingestion, cleaning, registry metadata, embeddings, vector-store access, and retrieval.
- `char_lab/llm/` owns model/client construction helpers.
- `char_lab/services/` owns rehearsal, actor turn generation, take sequencing, session lifecycle, and ProducerAgent orchestration.
- `char_lab_streamlit/` is the separate UI package.
- `scripts/` contains thin CLI entrypoints.

Core modules must not import `char_lab_streamlit/`. UI and scripts may import `char_lab`.
```

Expected: future agents have an explicit package-boundary rule.

- [ ] **Step 4: Update AGENTS model-path reference**

Replace:

```markdown
of models from `storylab/rag_lab/models.py`, primitive JSON values, or lists and
dictionaries containing those values.
```

with:

```markdown
of models from `char_lab/models.py`, primitive JSON values, or lists and
dictionaries containing those values.
```

Expected: AGENTS no longer directs agents to the old model path.

- [ ] **Step 5: Check current docs for stale required references**

Run:

```powershell
rg -n "storylab\.rag_lab|storylab/rag_lab" README.md AGENTS.MD docs --glob '!docs/archived/**' --glob '!docs/superpowers/plans/2026-05-*' --glob '!docs/superpowers/specs/2026-05-*'
```

Expected: no output from `README.md` or `AGENTS.MD`. Output from `docs/superpowers/specs/2026-06-02-char-lab-package-refactor-design.md` is acceptable where it describes the old package as historical context.

---

### Task 5: Update Any Remaining First-Party References

**Files:**

- Modify only files identified by the checks below.

- [ ] **Step 1: Search code and first-party docs for stale package references**

Run:

```powershell
rg -n "storylab\.rag_lab|from storylab|import storylab|storylab/rag_lab" char_lab scripts char_lab_streamlit tests README.md AGENTS.MD docs --glob '!docs/archived/**' --glob '!docs/superpowers/plans/2026-05-*' --glob '!docs/superpowers/specs/2026-05-*'
```

Expected: no output from code, tests, README, or AGENTS. Output from the active package-refactor spec is acceptable as historical context.

- [ ] **Step 2: Search for obsolete flat module names**

Run:

```powershell
rg -n "corpus_service|corpus_registry|corpus_cleaner|llm_client|actor_service|take_manager|session_service|producer_agent" char_lab scripts char_lab_streamlit tests README.md AGENTS.MD
```

Expected allowed matches:

- prompt file names such as `producer_agent_prompt.md`;
- variable names such as `actor_service`, `take_manager`, or `session_service`;
- test function names that describe the old class, such as `test_take_manager_*`;
- README command names such as `run_producer_agent.py`.

If the search returns an import path such as `char_lab.corpus_service`, replace it with the approved path from Task 3.

- [ ] **Step 3: Preserve intentional `rag_lab` artifact-path names**

Run:

```powershell
rg -n "rag_lab" char_lab tests README.md AGENTS.MD
```

Expected allowed matches in phase 1:

- `char_lab/config.py` property name `rag_runs_dir`;
- default artifact path `runs/rag_lab`;
- tests that assert the existing `rag_runs_dir` behavior.

Do not rename `rag_runs_dir` or `runs/rag_lab` in this phase.

---

### Task 6: Run Full Verification

**Files:**

- Verify: all modified code and docs.

- [ ] **Step 1: Run unit and integration tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Run Ruff**

Run:

```powershell
.\.venv\Scripts\ruff.exe check .
```

Expected: Ruff passes with no errors.

- [ ] **Step 3: Run Pyright**

Run:

```powershell
.\.venv\Scripts\pyright.exe
```

Expected: Pyright reports 0 errors.

- [ ] **Step 4: Run script import smoke checks**

Run:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --help
.\.venv\Scripts\python.exe scripts\run_session.py --help
.\.venv\Scripts\python.exe scripts\run_producer_agent.py --help
.\.venv\Scripts\python.exe scripts\ingest_corpus.py --help
```

Expected: each command prints usage text and exits with status 0.

---

### Task 7: Review Diff And Commit

**Files:**

- Commit: `char_lab/**`
- Commit deletions: `storylab/**`
- Commit: `scripts/*.py`
- Commit: `char_lab_streamlit/*.py`
- Commit: `tests/*.py`
- Commit: `README.md`
- Commit: `AGENTS.MD`
- Commit current non-archived docs only if intentionally updated by this refactor.

- [ ] **Step 1: Review the changed file list**

Run:

```powershell
git status --short
```

Expected: changed files include the package move, import updates, README, and AGENTS. Pre-existing unrelated files may still appear; do not stage them unless they were intentionally modified for this refactor.

- [ ] **Step 2: Review import-related diff**

Run:

```powershell
git diff -- char_lab scripts char_lab_streamlit tests README.md AGENTS.MD
```

Expected: the diff is import/package movement and documentation updates only. There should be no prompt content changes, JSON schema changes, or service behavior rewrites.

- [ ] **Step 3: Stage only refactor files**

Run:

```powershell
git add -- char_lab scripts char_lab_streamlit tests README.md AGENTS.MD
git add --update -- storylab
```

If a current doc outside README or AGENTS was intentionally updated for package-path consistency, stage it explicitly:

```powershell
git add -- docs/path/to/updated-file.md
```

Do not stage:

```text
docs/project-overview-audit.md
runs/sessions/20260528T085559Z_char-lab-runtime-session_take.json
runs/sessions/20260528T114321Z_char-lab-runtime-session_ready.json
runs/sessions/new format.json
```

unless the user explicitly asks to include those artifacts.

- [ ] **Step 4: Check staged diff**

Run:

```powershell
git diff --cached --stat
git diff --cached --name-status
```

Expected: staged files are only the package refactor and approved docs.

- [ ] **Step 5: Commit**

Run:

```powershell
git commit -m "Refactor core package to char_lab"
```

Expected: one commit records the package move, import updates, tests, README, and AGENTS documentation.

---

## Self-Review

Spec coverage:

- Package rename: Tasks 2 and 3.
- Root shared primitives, `llm/`, `corpus/`, and `services/`: Task 2.
- Scripts and Streamlit import updates: Task 3.
- Tests stay in place with imports updated: Task 3.
- README and AGENTS documentation updates: Task 4.
- No behavior, schema, prompt, or experiment operation changes: Tasks 5, 6, and 7 verification gates.
- Normal verification workflow: Task 6.

Marker scan:

- The plan contains no incomplete-work markers or unspecified implementation steps.

Type and path consistency:

- `ActorService` moves to `char_lab.services.actor`.
- `TakeManager` moves to `char_lab.services.take`.
- `SessionService` moves to `char_lab.services.session`.
- `ProducerAgent` moves to `char_lab.services.producer`.
- `RehearsalService` moves to `char_lab.services.rehearsal`.
- `CorpusService` and `CorpusIndex` move to `char_lab.corpus.service`.
- `CorpusRegistry` moves to `char_lab.corpus.registry`.
- `clean_corpus_text` moves to `char_lab.corpus.cleaner`.
- embedding helpers move to `char_lab.corpus.embeddings`.
- LLM client helpers move to `char_lab.llm.client`.
