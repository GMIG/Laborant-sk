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
