# Labrat-Only AE 3.6 Publication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish a history-preserving Labrat-only branch to `TuringCollegeSubmissions/ibiche-AE.3.6`.

**Architecture:** Keep the existing monorepo package layout and keep only the packages Labrat needs: `lab-core`, `toy-math-domain`, and `labrat-sk`. Remove Char Lab from the latest tree, update tooling and docs to stop referencing Char Lab, verify the Labrat package boundary, then push the publication branch to the new remote as `main`.

**Tech Stack:** Git, Python 3.13, setuptools editable packages, pytest, Ruff, Pyright, Streamlit.

---

## File Structure

Keep these runtime packages:

```text
packages/lab-core/
packages/toy-math-domain/
packages/labrat-sk/
```

Remove these Char Lab runtime and UI packages:

```text
packages/char-lab/
```

Keep Labrat prompts:

```text
prompts/labrat_planner_stage3.md
prompts/labrat_analyser.md
```

Remove Char Lab prompts:

```text
prompts/producer_agent_prompt.md
prompts/rehearsal_post_read_json.md
prompts/rehearsal_post_read_json_initial.md
prompts/rehearsal_post_read_json_v011.md
prompts/rehearsal_post_read_json_v012.md
prompts/rehearsal_pre_read_query.md
prompts/take_actor_prompt copy.md
prompts/take_actor_prompt.md
prompts/take_actor_prompt_ok_result.md
prompts/take_actor_prompt_v012.md
```

Keep Labrat/shared tests:

```text
tests/lab_core/
tests/llm/
tests/labrat_sk/
tests/labrat_streamlit/
tests/toy_math_domain/
tests/test_package_boundaries.py
```

Remove Char Lab-only tests:

```text
tests/corpus/
tests/scripts/
tests/services/
tests/session_viewer/
tests/streamlit/
tests/test_config.py
tests/test_logging_controls.py
tests/test_models.py
tests/test_runtime_logging.py
```

Remove Char Lab-only command-line examples and scripts:

```text
examples/
scripts/
```

Keep Labrat docs:

```text
docs/labrat/
docs/superpowers/
```

Remove current Char Lab docs:

```text
docs/char_lab/
```

Use `README_labrat_sk.md` as the source for the final root `README.md`, then remove `README_labrat_sk.md` from the latest tree.

## Task 1: Create Publication Branch And Remote

**Files:**
- Inspect only: Git branch state
- Inspect only: Git remotes

- [ ] **Step 1: Confirm current branch and clean tracked state**

Run:

```powershell
git status --short --branch
git branch -vv
git remote -v
```

Expected:

```text
current branch is main
main points at the intended Labrat commit
README_labrat_sk.md may appear as untracked
origin points at TuringCollegeSubmissions/ibiche-AE.2.5.git
```

- [ ] **Step 2: Create the publication branch**

Run:

```powershell
git switch -c labrat-only-ae36
```

Expected:

```text
Switched to a new branch 'labrat-only-ae36'
```

If the branch already exists from an earlier attempt, run this instead:

```powershell
git switch labrat-only-ae36
git reset --hard main
```

Expected:

```text
HEAD now matches the commit printed by `git rev-parse main`.
```

- [ ] **Step 3: Add the new remote without changing `origin`**

Run:

```powershell
git remote get-url ae36
```

Expected if the remote already exists:

```text
https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git
```

If Git reports that `ae36` is not a remote, run:

```powershell
git remote add ae36 https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git
```

Then run:

```powershell
git remote -v
```

Expected:

```text
ae36    https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git (fetch)
ae36    https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git (push)
origin  https://github.com/TuringCollegeSubmissions/ibiche-AE.2.5.git (fetch)
origin  https://github.com/TuringCollegeSubmissions/ibiche-AE.2.5.git (push)
```

- [ ] **Step 4: Inspect the new remote state**

Run:

```powershell
git ls-remote --heads ae36
```

Expected:

```text
no output if the new repository has no branches
```

If output includes `refs/heads/main`, note that the remote is not empty. The final push step must use either a normal push after integrating that commit or an intentional `--force-with-lease`.

## Task 2: Remove Char Lab Runtime, Docs, Scripts, Examples, And Prompts

**Files:**
- Delete: `packages/char-lab/`
- Delete: `docs/char_lab/`
- Delete: `scripts/`
- Delete: `examples/`
- Delete: `prompts/producer_agent_prompt.md`
- Delete: `prompts/rehearsal_post_read_json.md`
- Delete: `prompts/rehearsal_post_read_json_initial.md`
- Delete: `prompts/rehearsal_post_read_json_v011.md`
- Delete: `prompts/rehearsal_post_read_json_v012.md`
- Delete: `prompts/rehearsal_pre_read_query.md`
- Delete: `prompts/take_actor_prompt copy.md`
- Delete: `prompts/take_actor_prompt.md`
- Delete: `prompts/take_actor_prompt_ok_result.md`
- Delete: `prompts/take_actor_prompt_v012.md`

- [ ] **Step 1: Remove Char Lab directories with Git**

Run:

```powershell
git rm -r packages\char-lab docs\char_lab scripts examples
```

Expected: Git stages deletions for Char Lab runtime, Char Lab docs, Char Lab scripts, and Char Lab example inputs/sessions.

- [ ] **Step 2: Remove Char Lab prompts with Git**

Run:

```powershell
git rm "prompts\producer_agent_prompt.md" `
  "prompts\rehearsal_post_read_json.md" `
  "prompts\rehearsal_post_read_json_initial.md" `
  "prompts\rehearsal_post_read_json_v011.md" `
  "prompts\rehearsal_post_read_json_v012.md" `
  "prompts\rehearsal_pre_read_query.md" `
  "prompts\take_actor_prompt copy.md" `
  "prompts\take_actor_prompt.md" `
  "prompts\take_actor_prompt_ok_result.md" `
  "prompts\take_actor_prompt_v012.md"
```

Expected: Git stages only Char Lab prompt deletions. `prompts/labrat_planner_stage3.md` and `prompts/labrat_analyser.md` remain.

- [ ] **Step 3: Verify kept and removed prompt files**

Run:

```powershell
git status --short prompts
Get-ChildItem prompts | Select-Object -ExpandProperty Name
```

Expected current filesystem output:

```text
labrat_analyser.md
labrat_planner_stage3.md
```

- [ ] **Step 4: Commit runtime deletion**

Run:

```powershell
git commit -m "chore: remove char lab runtime from ae36 branch"
```

Expected: commit succeeds and includes only deleted Char Lab runtime, docs, scripts, examples, and prompts.

## Task 3: Remove Char Lab Tests

**Files:**
- Delete: `tests/corpus/`
- Delete: `tests/scripts/`
- Delete: `tests/services/`
- Delete: `tests/session_viewer/`
- Delete: `tests/streamlit/`
- Delete: `tests/test_config.py`
- Delete: `tests/test_logging_controls.py`
- Delete: `tests/test_models.py`
- Delete: `tests/test_runtime_logging.py`

- [ ] **Step 1: Remove Char Lab-only test directories**

Run:

```powershell
git rm -r tests\corpus tests\scripts tests\services tests\session_viewer tests\streamlit
```

Expected: Git stages deletions for Char Lab corpus, script-entrypoint, service, session-viewer, and Char Lab Streamlit tests.

- [ ] **Step 2: Remove Char Lab-only root tests**

Run:

```powershell
git rm tests\test_config.py tests\test_logging_controls.py tests\test_models.py tests\test_runtime_logging.py
```

Expected: Git stages deletions for root tests that import `char_lab`, `char_lab_streamlit`, `char_lab_session_viewer`, or Char Lab scripts.

- [ ] **Step 3: Verify no remaining test imports of Char Lab**

Run:

```powershell
rg -n "char_lab|char_lab_streamlit|char_lab_session_viewer" tests
```

Expected: no output.

- [ ] **Step 4: Commit test deletion**

Run:

```powershell
git commit -m "chore: remove char lab tests from ae36 branch"
```

Expected: commit succeeds and includes only Char Lab test deletions.

## Task 4: Update Tooling For Labrat-Only Source Roots

**Files:**
- Modify: `pytest.ini`
- Modify: `pyrightconfig.json`
- Modify: `ruff.toml`
- Modify: `tests/test_package_boundaries.py`

- [ ] **Step 1: Replace `pytest.ini`**

Replace `pytest.ini` with:

```ini
[pytest]
pythonpath =
    .
    packages/lab-core/src
    packages/toy-math-domain/src
    packages/labrat-sk/src
addopts = --import-mode=importlib
```

- [ ] **Step 2: Replace `pyrightconfig.json`**

Replace `pyrightconfig.json` with:

```json
{
  "typeCheckingMode": "basic",
  "include": [
    "packages/lab-core/src",
    "packages/toy-math-domain/src",
    "packages/labrat-sk/src",
    "tests"
  ],
  "exclude": [".venv", ".pytest_cache", ".ruff_cache", "runs"],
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
        "packages/labrat-sk/src"
      ]
    }
  ],
  "reportMissingTypeStubs": false
}
```

- [ ] **Step 3: Replace `ruff.toml`**

Replace `ruff.toml` with:

```toml
[lint.per-file-ignores]
"packages/labrat-sk/src/labrat_streamlit/app.py" = ["E402"]
```

- [ ] **Step 4: Replace `tests/test_package_boundaries.py`**

Replace `tests/test_package_boundaries.py` with:

```python
from __future__ import annotations

import ast
from pathlib import Path


SOURCE_ROOTS = {
    "lab_core": Path("packages/lab-core/src/lab_core"),
    "labrat_sk": Path("packages/labrat-sk/src/labrat_sk"),
    "toy_math_domain": Path("packages/toy-math-domain/src/toy_math_domain"),
}

FORBIDDEN_IMPORTS = {
    "lab_core": ("char_lab", "labrat_sk", "toy_math_domain"),
    "labrat_sk": ("char_lab",),
    "toy_math_domain": ("char_lab", "labrat_sk"),
}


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
    for package_name, root in SOURCE_ROOTS.items():
        assert root.exists(), f"no source root found for {package_name}: {root}"
        for path in root.rglob("*.py"):
            for imported_name in _imported_module_names(path):
                for forbidden_prefix in FORBIDDEN_IMPORTS[package_name]:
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

- [ ] **Step 5: Run boundary test**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py -q
```

Expected:

```text
1 passed
```

- [ ] **Step 6: Commit tooling update**

Run:

```powershell
git add pytest.ini pyrightconfig.json ruff.toml tests\test_package_boundaries.py
git commit -m "chore: update tooling for labrat-only branch"
```

Expected: commit succeeds and includes only tooling and boundary-test updates.

## Task 5: Update READMEs And Package Docs

**Files:**
- Modify: `README.md`
- Delete: `README_labrat_sk.md`
- Modify: `packages/lab-core/README.md`
- Modify: `packages/toy-math-domain/README.md`
- Modify: `packages/labrat-sk/README.md`

- [ ] **Step 1: Promote `README_labrat_sk.md` to root README content**

Use the current contents of `README_labrat_sk.md` as the replacement content for `README.md`.

After the replacement, remove the standalone staging file:

```powershell
Remove-Item -LiteralPath README_labrat_sk.md
```

Expected:

```text
README.md is Labrat/Laborant-focused
README_labrat_sk.md no longer exists
```

- [ ] **Step 2: Fix stale source paths in root README**

In `README.md`, replace the three entries in the "Important files" table:

```text
`labrat_streamlit/app.py`
`labrat_streamlit/state.py`
`labrat_streamlit/components.py`
```

with:

```text
`packages/labrat-sk/src/labrat_streamlit/app.py`
`packages/labrat-sk/src/labrat_streamlit/state.py`
`packages/labrat-sk/src/labrat_streamlit/components.py`
```

Replace the final important-files row:

```text
`pyproject.toml` | Package metadata and dependencies.
```

with:

```text
`packages/labrat-sk/pyproject.toml` | Package metadata and dependencies for the Labrat UI/workflow package.
```

- [ ] **Step 3: Replace `packages/lab-core/README.md`**

Replace `packages/lab-core/README.md` with:

````markdown
# lab-core

Shared infrastructure for the Labrat/Laborant workspace packages.

## Owns

- `lab_core.models.LLMSettings`
- `lab_core.config.ProviderSettings`
- provider defaults and project-root discovery
- shared LLM settings merge/path helpers
- `lab_core.llm.client.build_chat_model`
- message content normalization helpers
- generic runtime invocation logging helpers

## Must Not Import

- `char_lab`
- `labrat_sk`
- `toy_math_domain`

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core tests\llm -q
.venv\Scripts\python.exe -m ruff check packages\lab-core\src tests\lab_core tests\llm
```
````

- [ ] **Step 4: Replace `packages/toy-math-domain/README.md`**

Replace `packages/toy-math-domain/README.md` with:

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
.venv\Scripts\python.exe -m ruff check packages\toy-math-domain\src tests\toy_math_domain
```
````

- [ ] **Step 5: Replace `packages/labrat-sk/README.md`**

Replace `packages/labrat-sk/README.md` with:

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

Run from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run packages\labrat-sk\src\labrat_streamlit\app.py
```

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\labrat_sk tests\labrat_streamlit -q
.venv\Scripts\python.exe -m ruff check packages\labrat-sk\src tests\labrat_sk tests\labrat_streamlit
```
````

- [ ] **Step 6: Verify README no longer advertises Char Lab runtime**

Run:

```powershell
rg -n "packages/char-lab|char_lab_streamlit|char_lab_session_viewer|docs/char_lab|Character Lab" README.md packages\lab-core\README.md packages\toy-math-domain\README.md packages\labrat-sk\README.md
```

Expected: no output.

This command may still find `char_lab` in "Must Not Import" sections; those are acceptable:

```powershell
rg -n "char_lab" README.md packages\lab-core\README.md packages\toy-math-domain\README.md packages\labrat-sk\README.md
```

Expected acceptable output only in package boundary statements such as `must not import char_lab`.

- [ ] **Step 7: Commit README updates**

Run:

```powershell
git add README.md packages\lab-core\README.md packages\toy-math-domain\README.md packages\labrat-sk\README.md
git add -u README_labrat_sk.md
git commit -m "docs: focus readmes on labrat publication"
```

Expected: commit succeeds. The commit includes root README replacement, package README updates, and removal of `README_labrat_sk.md` if it was tracked or staged as a deletion.

## Task 6: Update Dependencies And Remove Char Lab-Only Settings

**Files:**
- Modify: `requirements.txt`
- Modify: `settings.json`
- Inspect: `.env`

- [ ] **Step 1: Replace `requirements.txt`**

Replace `requirements.txt` with:

```text
python-dotenv
pydantic>=2
langchain-core
langchain-openai
langchain-ollama
langgraph
httpx
streamlit
streamlit-code-editor
pytest
ruff
pyright
```

- [ ] **Step 2: Inspect `settings.json`**

Run:

```powershell
Get-Content -Raw settings.json
```

Expected: `settings.json` contains a `labrat` section. If it also contains Char Lab-only sections such as `paths`, `embeddings`, `llm.rehearsal_pre_read`, `llm.actor_turn`, `llm.producer_agent`, `rehearsal`, or `async_limits`, remove those Char Lab-only sections and keep provider settings needed by `lab_core`.

The Labrat-only shape should be equivalent to:

```json
{
  "provider": {
    "openrouter_base_url": "https://openrouter.ai/api/v1",
    "ollama_base_url": "http://localhost:11434"
  },
  "labrat": {
    "planner": {
      "provider": "openrouter",
      "model": "openai/gpt-5.4",
      "temperature": 0,
      "max_tokens": 2000,
      "prompt_path": "prompts/labrat_planner_stage3.md"
    },
    "analyser": {
      "provider": "openrouter",
      "model": "openai/gpt-5.4",
      "temperature": 0,
      "max_tokens": 1200,
      "prompt_path": "prompts/labrat_analyser.md"
    },
    "limits": {
      "max_graph_loop_iterations": 12,
      "max_probe_calls": 20,
      "max_script_save_attempts": 20,
      "script_execution_timeout_seconds": 120.0
    },
    "langsmith": {
      "enabled": false,
      "project_name": "labrat-sk",
      "run_name_prefix": "labrat",
      "include_payloads": false
    }
  }
}
```

- [ ] **Step 3: Verify `.env` is not staged**

Run:

```powershell
git status --short .env
```

Expected: no output. Do not commit `.env`.

- [ ] **Step 4: Commit dependency and settings updates**

Run:

```powershell
git add requirements.txt settings.json
git commit -m "chore: trim dependencies for labrat publication"
```

Expected: commit succeeds and does not include `.env`.

## Task 7: Run Labrat-Only Verification

**Files:**
- Modify only files needed to fix verification failures.

- [ ] **Step 1: Run forbidden import scans**

Run:

```powershell
rg -n "from char_lab|import char_lab" packages\labrat-sk\src packages\toy-math-domain\src packages\lab-core\src tests
rg -n "from labrat_sk|import labrat_sk" packages\toy-math-domain\src packages\lab-core\src
rg -n "from toy_math_domain|import toy_math_domain" packages\lab-core\src
```

Expected: no output from all three commands.

- [ ] **Step 2: Run focused tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py tests\lab_core tests\llm tests\toy_math_domain tests\labrat_sk tests\labrat_streamlit -q
```

Expected: all selected tests pass.

- [ ] **Step 3: Run full tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: all remaining tests pass.

- [ ] **Step 4: Run full lint**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected:

```text
All checks passed!
```

- [ ] **Step 5: Run type check**

Run:

```powershell
.venv\Scripts\pyright.exe
```

Expected:

```text
0 errors, 0 warnings, 0 informations
```

- [ ] **Step 6: Run whitespace check**

Run:

```powershell
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 7: Commit verification fixes only when files changed**

If any files changed while fixing verification failures, run:

```powershell
git add packages tests README.md requirements.txt settings.json pytest.ini pyrightconfig.json ruff.toml
git commit -m "fix: verify labrat-only publication branch"
```

Expected: commit succeeds only if verification fixes were required. If no files changed during Task 7, skip this commit.

## Task 8: Push To AE 3.6 Remote

**Files:**
- No file changes.

- [ ] **Step 1: Confirm branch and clean status**

Run:

```powershell
git status --short --branch
git branch --show-current
```

Expected:

```text
## labrat-only-ae36
labrat-only-ae36
```

No modified, staged, deleted, or untracked files should be shown.

- [ ] **Step 2: Confirm remote destination**

Run:

```powershell
git remote -v
git ls-remote --heads ae36
```

Expected:

```text
ae36 points at https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git
```

If `git ls-remote --heads ae36` prints no `refs/heads/main`, use a normal push in Step 3.

If `git ls-remote --heads ae36` prints `refs/heads/main`, inspect the remote branch first:

```powershell
git fetch ae36 main
git log --oneline --decorate --max-count=5 ae36/main
```

If `ae36/main` is only an initial README or license commit and the user confirms replacement, use the force-with-lease command in Step 4.

- [ ] **Step 3: Push to empty AE 3.6 repository**

Run this if `ae36` has no `main` branch:

```powershell
git push -u ae36 labrat-only-ae36:main
```

Expected:

```text
branch 'labrat-only-ae36' set up to track 'ae36/main'
```

- [ ] **Step 4: Push over an intentional initial remote main**

Run this only if `ae36/main` exists and the user has confirmed replacing it:

```powershell
git push -u ae36 labrat-only-ae36:main --force-with-lease
```

Expected:

```text
branch 'labrat-only-ae36' set up to track 'ae36/main'
```

- [ ] **Step 5: Verify GitHub branch state**

Run:

```powershell
git ls-remote --heads ae36 main
git rev-parse HEAD
```

Expected: the SHA printed for `refs/heads/main` on `ae36` matches local `HEAD`.
