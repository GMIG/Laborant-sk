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
