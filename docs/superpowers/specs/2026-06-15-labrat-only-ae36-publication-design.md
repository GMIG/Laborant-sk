# Labrat-Only AE 3.6 Publication Design

## Goal

Prepare a branch for `TuringCollegeSubmissions/ibiche-AE.3.6` whose latest
tree contains the Labrat/Laborant project only, while preserving the current
repository history.

The new repository should keep the current monorepo package layout:

```text
packages/
  lab-core/
  toy-math-domain/
  labrat-sk/
```

Char Lab should not be present in the latest pushed tree.

## Chosen Approach

Use a normal Git branch based on the current local `main`, remove Char Lab from
that branch, commit the removal and documentation updates, then push that branch
to the new GitHub repository as `main`.

This preserves commit history. Because history is preserved, old commits may
still contain Char Lab files. The acceptance target is that the latest tree in
`ibiche-AE.3.6` is Labrat-only.

## Branch And Remote

Create a local publication branch, for example:

```text
labrat-only-ae36
```

Add the new GitHub repository as a separate remote, for example:

```text
ae36 -> https://github.com/TuringCollegeSubmissions/ibiche-AE.3.6.git
```

Push the publication branch to the new remote as:

```text
main
```

Do not overwrite the existing `origin` remote. `origin` should continue to
point at the current `ibiche-AE.2.5` repository.

## Files To Remove

Remove Char Lab runtime and UI packages:

```text
packages/char-lab/
```

Remove current Char Lab-only docs:

```text
docs/char_lab/
```

Remove Char Lab-only tests, scripts, examples, prompts, or images if they are
not used by Labrat, `lab-core`, or `toy-math-domain`.

Historical `docs/superpowers` design and plan records may remain unless they
break verification or make the submission confusing. They are dated project
history, not runtime code.

## Files To Keep

Keep Labrat and its direct dependencies:

```text
packages/lab-core/
packages/toy-math-domain/
packages/labrat-sk/
prompts/labrat_planner_stage3.md
prompts/labrat_analyser.md
tests/lab_core/
tests/toy_math_domain/
tests/labrat_sk/
tests/labrat_streamlit/
tests/test_package_boundaries.py
docs/labrat/
```

Keep root configuration files needed for local development and verification:

```text
requirements.txt
settings.json
pytest.ini
pyrightconfig.json
ruff.toml
.streamlit/config.toml
AGENTS.MD
```

## Documentation Updates

Make the root `README.md` Labrat-focused. It should explain:

- what Laborant/Labrat is
- that this is an MVP, not a production sandbox
- how to install the three local packages
- how to run the Streamlit app
- what model/provider configuration is needed
- how to run focused and full verification

Use `README_labrat_sk.md` as source material if it is still the desired
submission README.

Update package READMEs and tooling paths so they no longer mention
`packages/char-lab`.

## Tooling Updates

Update `pytest.ini` so `pythonpath` includes only:

```text
.
packages/lab-core/src
packages/toy-math-domain/src
packages/labrat-sk/src
```

Update `pyrightconfig.json` so `include` and `extraPaths` remove:

```text
packages/char-lab/src
```

Update `ruff.toml` so Char Lab Streamlit path ignores are removed.

Update package boundary tests so the acceptance rules are:

- `labrat-sk` does not import `char_lab`
- `toy-math-domain` does not import `char_lab` or `labrat_sk`
- `lab-core` does not import Labrat, toy math, or Char Lab packages

## Verification

Before pushing, run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_package_boundaries.py tests\lab_core tests\toy_math_domain tests\labrat_sk tests\labrat_streamlit -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\pyright.exe
git diff --check
```

Run the full test suite after Char Lab tests are removed or excluded:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Publishing

After verification passes, push the local publication branch to the new remote:

```powershell
git push -u ae36 labrat-only-ae36:main
```

If the new GitHub repository is empty, this creates its `main` branch. If it
already has an initial commit, inspect it before pushing and either merge it or
force-update that remote `main` intentionally.

## Non-Goals

- Do not flatten the package layout.
- Do not rewrite or filter Git history.
- Do not remove `lab-core` or `toy-math-domain`.
- Do not push to the old `origin` repository as part of this publication task.
- Do not make `origin/main` match the Labrat-only branch unless requested
  separately.

## Risks

Because history is preserved, Char Lab remains discoverable in older commits.
This is intentional for this publication path.

Removing Char Lab from the latest tree may expose accidental dependencies in
tests, docs, imports, or tool configuration. The boundary scans and full local
verification should catch those before the branch is pushed.
