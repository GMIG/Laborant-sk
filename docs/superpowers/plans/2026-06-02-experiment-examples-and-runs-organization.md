# Experiment Examples And Runs Organization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move source-controlled experiment/session examples under `examples/` while keeping generated run outputs under ignored `runs/` folders.

**Architecture:** `examples/` becomes the only committed home for reusable sample inputs and seed sessions. `runs/experiments/` and `runs/sessions/` remain runtime output locations, but generated JSON there is untracked and ignored. Runtime behavior stays the same except the ProducerAgent CLI default seed path points to `examples/sessions/sample_runtime_session.json`.

**Tech Stack:** Python, pytest, ruff, pyright, PowerShell, git.

---

## Scope Decision

Do not migrate existing `runs/experiments/*.json` or `runs/sessions/*.json` into `examples/`. They are generated history, not curated examples. Use `git rm --cached` so those files remain on the local filesystem but stop being tracked after `.gitignore` is updated.

The curated session examples are the existing files in `preset/`:

- `preset/sample_runtime_session.json`
- `preset/sample_rehearsal_and_take.json`

The curated experiment examples are the existing root-level template and named-input folders:

- `experiment_input_templates/*.json`
- `experiment_inputs/*.json`

Historical design docs and implementation plans under `docs/superpowers/` may mention old paths. Leave historical references alone unless they are the new plan or approved design spec.

## File Structure

Create:

- `examples/experiment_input_templates/`: generic operation input envelopes.
- `examples/experiment_inputs/`: named concrete experiment input envelopes.
- `examples/sessions/`: curated session seed and saved-session examples.
- `runs/experiments/.gitkeep`: keeps the generated experiment output directory in git.
- `runs/sessions/.gitkeep`: keeps the generated session output directory in git.

Move:

- `experiment_input_templates/generate_pre_read_query_input.json` -> `examples/experiment_input_templates/generate_pre_read_query_input.json`
- `experiment_input_templates/retrieve_rehearsal_fragments_input.json` -> `examples/experiment_input_templates/retrieve_rehearsal_fragments_input.json`
- `experiment_input_templates/generate_post_read_instruction_input.json` -> `examples/experiment_input_templates/generate_post_read_instruction_input.json`
- `experiment_input_templates/generate_turn_input.json` -> `examples/experiment_input_templates/generate_turn_input.json`
- `experiment_input_templates/run_take_input.json` -> `examples/experiment_input_templates/run_take_input.json`
- `experiment_inputs/generate_pre_read_query_input_fekla.json` -> `examples/experiment_inputs/generate_pre_read_query_input_fekla.json`
- `experiment_inputs/retrieve_rehearsal_fragments_input_fekla.json` -> `examples/experiment_inputs/retrieve_rehearsal_fragments_input_fekla.json`
- `experiment_inputs/generate_post_read_instruction_input_fekla.json` -> `examples/experiment_inputs/generate_post_read_instruction_input_fekla.json`
- `experiment_inputs/generate_pre_read_query_input_papa.json` -> `examples/experiment_inputs/generate_pre_read_query_input_papa.json`
- `experiment_inputs/retrieve_rehearsal_fragments_input_papa.json` -> `examples/experiment_inputs/retrieve_rehearsal_fragments_input_papa.json`
- `experiment_inputs/generate_post_read_instruction_input_papa.json` -> `examples/experiment_inputs/generate_post_read_instruction_input_papa.json`
- `experiment_inputs/generate_pre_read_query_input_silver.json` -> `examples/experiment_inputs/generate_pre_read_query_input_silver.json`
- `experiment_inputs/retrieve_rehearsal_fragments_input_silver.json` -> `examples/experiment_inputs/retrieve_rehearsal_fragments_input_silver.json`
- `experiment_inputs/generate_post_read_instruction_input_silver.json` -> `examples/experiment_inputs/generate_post_read_instruction_input_silver.json`
- `experiment_inputs/run_take_input.json` -> `examples/experiment_inputs/run_take_input.json`
- `preset/sample_runtime_session.json` -> `examples/sessions/sample_runtime_session.json`
- `preset/sample_rehearsal_and_take.json` -> `examples/sessions/sample_rehearsal_and_take.json`

Modify:

- `.gitignore`: ignore generated run JSON under `runs/experiments/` and `runs/sessions/`, while allowing `.gitkeep`.
- `scripts/run_producer_agent.py`: update `DEFAULT_SESSION_PATH`.
- `tests/scripts/test_run_experiment.py`: assert templates live under `examples/experiment_input_templates/`.
- `tests/scripts/test_run_producer_agent.py`: assert the CLI default points to `examples/sessions/sample_runtime_session.json`.
- `README.md`: update user-facing commands and path descriptions.
- `AGENTS.MD`: update agent-facing architecture rules for examples and ignored generated runs.

Do not modify:

- `scripts/run_experiment.py`: output semantics and operation registry are already correct.
- `scripts/run_session.py`: generated session outputs should still default to `runs/sessions/`.
- `char_lab_streamlit/state.py`: saved-session loader should continue reading runtime saves from `runs/sessions/`.
- `char_lab_streamlit/components.py`: the user-facing empty-state message for runtime saved sessions may continue saying `runs/sessions`.

### Task 1: Move Curated Example Files

**Files:**
- Create: `examples/experiment_input_templates/`
- Create: `examples/experiment_inputs/`
- Create: `examples/sessions/`
- Move: `experiment_input_templates/*.json`
- Move: `experiment_inputs/*.json`
- Move: `preset/*.json`

- [ ] **Step 1: Create the target example directories**

Run:

```powershell
New-Item -ItemType Directory -Force -Path `
  'examples\experiment_input_templates', `
  'examples\experiment_inputs', `
  'examples\sessions' | Out-Null
```

Expected: no output.

- [ ] **Step 2: Move operation template envelopes with git**

Run:

```powershell
git mv -- 'experiment_input_templates/generate_pre_read_query_input.json' 'examples/experiment_input_templates/generate_pre_read_query_input.json'
git mv -- 'experiment_input_templates/retrieve_rehearsal_fragments_input.json' 'examples/experiment_input_templates/retrieve_rehearsal_fragments_input.json'
git mv -- 'experiment_input_templates/generate_post_read_instruction_input.json' 'examples/experiment_input_templates/generate_post_read_instruction_input.json'
git mv -- 'experiment_input_templates/generate_turn_input.json' 'examples/experiment_input_templates/generate_turn_input.json'
git mv -- 'experiment_input_templates/run_take_input.json' 'examples/experiment_input_templates/run_take_input.json'
```

Expected: no output.

- [ ] **Step 3: Move named experiment input envelopes with git**

Run:

```powershell
git mv -- 'experiment_inputs/generate_pre_read_query_input_fekla.json' 'examples/experiment_inputs/generate_pre_read_query_input_fekla.json'
git mv -- 'experiment_inputs/retrieve_rehearsal_fragments_input_fekla.json' 'examples/experiment_inputs/retrieve_rehearsal_fragments_input_fekla.json'
git mv -- 'experiment_inputs/generate_post_read_instruction_input_fekla.json' 'examples/experiment_inputs/generate_post_read_instruction_input_fekla.json'
git mv -- 'experiment_inputs/generate_pre_read_query_input_papa.json' 'examples/experiment_inputs/generate_pre_read_query_input_papa.json'
git mv -- 'experiment_inputs/retrieve_rehearsal_fragments_input_papa.json' 'examples/experiment_inputs/retrieve_rehearsal_fragments_input_papa.json'
git mv -- 'experiment_inputs/generate_post_read_instruction_input_papa.json' 'examples/experiment_inputs/generate_post_read_instruction_input_papa.json'
git mv -- 'experiment_inputs/generate_pre_read_query_input_silver.json' 'examples/experiment_inputs/generate_pre_read_query_input_silver.json'
git mv -- 'experiment_inputs/retrieve_rehearsal_fragments_input_silver.json' 'examples/experiment_inputs/retrieve_rehearsal_fragments_input_silver.json'
git mv -- 'experiment_inputs/generate_post_read_instruction_input_silver.json' 'examples/experiment_inputs/generate_post_read_instruction_input_silver.json'
git mv -- 'experiment_inputs/run_take_input.json' 'examples/experiment_inputs/run_take_input.json'
```

Expected: no output.

- [ ] **Step 4: Move curated session examples with git**

Run:

```powershell
git mv -- 'preset/sample_runtime_session.json' 'examples/sessions/sample_runtime_session.json'
git mv -- 'preset/sample_rehearsal_and_take.json' 'examples/sessions/sample_rehearsal_and_take.json'
```

Expected: no output.

- [ ] **Step 5: Verify the moved files exist in the selected structure**

Run:

```powershell
Get-ChildItem -Recurse -File -Path 'examples' | Select-Object -ExpandProperty FullName
```

Expected: output includes:

```text
...\examples\experiment_input_templates\generate_pre_read_query_input.json
...\examples\experiment_input_templates\retrieve_rehearsal_fragments_input.json
...\examples\experiment_input_templates\generate_post_read_instruction_input.json
...\examples\experiment_input_templates\generate_turn_input.json
...\examples\experiment_input_templates\run_take_input.json
...\examples\experiment_inputs\generate_pre_read_query_input_fekla.json
...\examples\experiment_inputs\retrieve_rehearsal_fragments_input_fekla.json
...\examples\experiment_inputs\generate_post_read_instruction_input_fekla.json
...\examples\experiment_inputs\generate_pre_read_query_input_papa.json
...\examples\experiment_inputs\retrieve_rehearsal_fragments_input_papa.json
...\examples\experiment_inputs\generate_post_read_instruction_input_papa.json
...\examples\experiment_inputs\generate_pre_read_query_input_silver.json
...\examples\experiment_inputs\retrieve_rehearsal_fragments_input_silver.json
...\examples\experiment_inputs\generate_post_read_instruction_input_silver.json
...\examples\experiment_inputs\run_take_input.json
...\examples\sessions\sample_runtime_session.json
...\examples\sessions\sample_rehearsal_and_take.json
```

### Task 2: Update CLI Defaults And Tests

**Files:**
- Modify: `scripts/run_producer_agent.py`
- Modify: `tests/scripts/test_run_experiment.py`
- Modify: `tests/scripts/test_run_producer_agent.py`

- [ ] **Step 1: Update the experiment template path test**

In `tests/scripts/test_run_experiment.py`, replace:

```python
def test_only_approved_input_templates_exist() -> None:
    template_dir = Path("experiment_input_templates")
```

with:

```python
def test_only_approved_input_templates_exist() -> None:
    template_dir = Path("examples") / "experiment_input_templates"
```

- [ ] **Step 2: Add a concrete ProducerAgent default path assertion**

In `tests/scripts/test_run_producer_agent.py`, add the import:

```python
from pathlib import Path
```

Then add this test after `test_parse_args_defaults_session_phase_to_draft_and_warning_logs`:

```python
def test_default_session_path_points_to_examples_session_seed():
    assert DEFAULT_SESSION_PATH == (
        Path("examples") / "sessions" / "sample_runtime_session.json"
    )
```

- [ ] **Step 3: Run the targeted tests to see the expected default-path failure**

Run:

```powershell
pytest tests/scripts/test_run_experiment.py::test_only_approved_input_templates_exist tests/scripts/test_run_producer_agent.py::test_default_session_path_points_to_examples_session_seed -q
```

Expected: `test_only_approved_input_templates_exist` passes after Task 1, and `test_default_session_path_points_to_examples_session_seed` fails because the runtime default still points to `preset/sample_runtime_session.json`.

- [ ] **Step 4: Update the ProducerAgent CLI default seed path**

In `scripts/run_producer_agent.py`, replace:

```python
DEFAULT_SESSION_PATH = Path("preset") / "sample_runtime_session.json"
```

with:

```python
DEFAULT_SESSION_PATH = Path("examples") / "sessions" / "sample_runtime_session.json"
```

- [ ] **Step 5: Run the targeted tests again**

Run:

```powershell
pytest tests/scripts/test_run_experiment.py::test_only_approved_input_templates_exist tests/scripts/test_run_producer_agent.py::test_default_session_path_points_to_examples_session_seed tests/scripts/test_run_producer_agent.py::test_parse_args_defaults_session_phase_to_draft_and_warning_logs -q
```

Expected: all selected tests pass.

### Task 3: Update Documentation And Agent Instructions

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.MD`

- [ ] **Step 1: Update README command paths**

In `README.md`, replace current command paths as follows:

```text
preset/sample_runtime_session.json
```

becomes:

```text
examples/sessions/sample_runtime_session.json
```

```text
experiment_input_templates/
```

becomes:

```text
examples/experiment_input_templates/
```

```text
experiment_input_templates/<operation>_input.json
```

becomes:

```text
examples/experiment_input_templates/<operation>_input.json
```

Keep `runs/sessions/` in sections that describe generated runtime session saves. Keep `runs/experiments/` in sections that describe generated experiment outputs and previous-run references.

- [ ] **Step 2: Update README prose for examples**

In the "Experiment Runner" section, replace:

```markdown
Input templates live in `experiment_input_templates/`. Each template is a full input envelope for one operation:
```

with:

```markdown
Input templates live in `examples/experiment_input_templates/`. Each template is a full input envelope for one operation:
```

Then add this paragraph after the list of input template files:

```markdown
Named example inputs live in `examples/experiment_inputs/`. Generated experiment outputs remain under `runs/experiments/` and are local runtime artifacts.
```

In the "Session Runner" section, make sure the draft seed examples use:

```text
examples/sessions/sample_runtime_session.json
```

and that generated output examples still use:

```text
runs/sessions/<name>.json
```

- [ ] **Step 3: Update AGENTS experiment runner rules**

In `AGENTS.MD`, replace the paragraph beginning with:

```markdown
Experiment inputs live only as complete operation envelopes in
`experiment_input_templates/`:
```

with:

```markdown
Experiment input templates live only as complete operation envelopes in
`examples/experiment_input_templates/`:
```

Keep the existing five template filenames below that paragraph.

After the five template filenames, add:

```markdown
Named concrete example inputs may live in `examples/experiment_inputs/`, but
they must also be complete operation envelopes. Do not add separate object
templates such as `actor_config.json`, `scene.json`, or `llm_settings.json`.

Curated session examples live in `examples/sessions/`. Generated session
outputs live in `runs/sessions/`.
```

Then replace the existing "Do not add separate object templates..." paragraph with this wording if it still remains elsewhere in the same section:

```markdown
Objects inside input envelopes should be raw JSON forms of models from
`char_lab/models.py`, primitive JSON values, or lists and dictionaries
containing those values.
```

- [ ] **Step 4: Clarify generated experiment outputs in AGENTS**

In `AGENTS.MD`, replace:

```markdown
Experiment outputs are written to `runs/experiments/` with filenames ending in
`_output.json`.
```

with:

```markdown
Experiment outputs are generated local artifacts written to
`runs/experiments/` with filenames ending in `_output.json`.
```

Keep the existing output wrapper field list and secret-sanitization rule.

- [ ] **Step 5: Check active documentation references**

Run:

```powershell
rg -n "experiment_input_templates|experiment_inputs|preset/" README.md AGENTS.MD scripts tests char_lab char_lab_streamlit
```

Expected:

- all `experiment_input_templates` matches in active docs, scripts, or tests use `examples/experiment_input_templates`;
- all `experiment_inputs` matches in active docs, scripts, or tests use `examples/experiment_inputs`;
- there are no `preset/` matches in active docs, scripts, or tests.

### Task 4: Ignore Generated Runs And Untrack Existing Run JSON

**Files:**
- Modify: `.gitignore`
- Create: `runs/experiments/.gitkeep`
- Create: `runs/sessions/.gitkeep`
- Untrack: `runs/experiments/*.json`
- Untrack: `runs/sessions/*.json`

- [ ] **Step 1: Update `.gitignore`**

Add these lines after the existing `runs/legacy/*` rule:

```gitignore
runs/experiments/*
!runs/experiments/.gitkeep
runs/sessions/*
!runs/sessions/.gitkeep
```

Keep all existing rules.

- [ ] **Step 2: Add directory marker files**

Create `runs/experiments/.gitkeep` with:

```text
keep generated experiment output directory
```

Create `runs/sessions/.gitkeep` with:

```text
keep generated session output directory
```

- [ ] **Step 3: Untrack generated run JSON without deleting local files**

Run:

```powershell
git rm --cached -- 'runs/experiments/*.json' 'runs/sessions/*.json'
```

Expected: git reports removed tracked JSON paths. The files remain on disk because `--cached` only updates the index.

- [ ] **Step 4: Verify local generated files still exist**

Run:

```powershell
Get-ChildItem -File -Path 'runs\experiments','runs\sessions' | Select-Object -First 5 -ExpandProperty FullName
```

Expected: output shows local JSON files still present in one or both generated output folders.

- [ ] **Step 5: Verify git sees generated JSON as ignored**

Run:

```powershell
git status --short --ignored runs/experiments runs/sessions
```

Expected: `.gitkeep` files are tracked or staged, and generated `*.json` files appear as ignored paths with `!!`.

### Task 5: Full Verification And Commit

**Files:**
- Verify all changed files from Tasks 1 through 4.

- [ ] **Step 1: Format**

Run:

```powershell
ruff format .
```

Expected: formatter completes successfully. It may report changed files or that files were left unchanged.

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

Expected: no lint violations.

- [ ] **Step 4: Run type check**

Run:

```powershell
pyright
```

Expected: no type errors.

- [ ] **Step 5: Check CLI help still works**

Run:

```powershell
python scripts/run_experiment.py --help
python scripts/run_session.py --help
python scripts/run_producer_agent.py --help
```

Expected: each command prints help and exits successfully.

- [ ] **Step 6: Check active stale references again**

Run:

```powershell
rg -n "experiment_input_templates|experiment_inputs|preset/" README.md AGENTS.MD scripts tests char_lab char_lab_streamlit
```

Expected:

- no active `preset/` references;
- no root-level `experiment_input_templates/` references;
- no root-level `experiment_inputs/` references;
- matches may remain for `examples/experiment_input_templates/` and `examples/experiment_inputs/`.

- [ ] **Step 7: Inspect the staged scope**

Run:

```powershell
git status --short
git diff --stat
```

Expected: changes are limited to example moves, `.gitignore`, `.gitkeep`, `README.md`, `AGENTS.MD`, `scripts/run_producer_agent.py`, and the two script tests. Generated run JSON paths should appear as deleted from git tracking, not physically removed from the local filesystem.

- [ ] **Step 8: Commit**

Run:

```powershell
git add -- README.md AGENTS.MD .gitignore scripts/run_producer_agent.py tests/scripts/test_run_experiment.py tests/scripts/test_run_producer_agent.py examples runs/experiments/.gitkeep runs/sessions/.gitkeep
git diff --cached --stat
git commit -m "Organize experiment examples and generated runs"
```

Expected: commit succeeds. If git prints the known `packed-refs.lock` warning after creating the commit, confirm with:

```powershell
git log -1 --oneline
git status --short
```

Do not remove `.git/packed-refs.lock` while any git process is running.
