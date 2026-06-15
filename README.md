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
