# Test Organization Design

## Status

Approved design direction for implementation planning.

## Summary

Reorganize the existing flat `tests/` directory to mirror the current project
architecture:

```text
tests/
  test_models.py
  test_config.py
  test_runtime_logging.py
  test_run_logger.py
  test_logging_controls.py

  corpus/
    test_cleaner.py
    test_registry.py
    test_service.py

  llm/
    test_client.py

  services/
    test_actor.py
    test_take.py
    test_rehearsal.py
    test_session.py
    test_producer.py

  streamlit/
    test_app.py
    test_components.py
    test_session_builder.py
    test_state.py

  scripts/
    test_run_experiment.py
    test_run_producer_agent.py
    test_run_session.py
```

This is a file organization refactor only. It should not change production
behavior, test assertions, fixtures, helper classes, or test coverage.

## Goals

- Make tests reflect the `char_lab/`, `char_lab_streamlit/`, and `scripts/`
  boundaries.
- Keep core shared tests visible at the root of `tests/`.
- Keep UI tests separate from core runtime tests.
- Keep CLI entrypoint tests separate from service tests.
- Preserve test discovery with the existing `pytest.ini`.
- Keep the first pass mechanical: move and rename files only.

## Non-Goals

- No production code changes.
- No test assertion rewrites.
- No fixture extraction.
- No large-file splitting in this phase.
- No new `conftest.py` unless test discovery requires it.
- No changes to pytest configuration unless verification shows it is necessary.

## Selected Approach

Use package-mirrored folders with behavior-oriented file names. This reinforces
the production package boundaries without inventing a separate test architecture.

The current runtime workflows overlap heavily: rehearsal uses corpus, sessions
use rehearsal and takes, and ProducerAgent uses session services. Grouping tests
primarily by workflow would blur the package boundaries that were just clarified.

Large test files such as `test_rehearsal.py`, `test_producer_agent.py`, and
`test_session_service.py` should move intact for this phase. Splitting them can
be a later targeted cleanup after the folder layout is stable.

## File Moves

Move corpus tests:

```text
tests/test_corpus_cleaner.py  -> tests/corpus/test_cleaner.py
tests/test_corpus_registry.py -> tests/corpus/test_registry.py
tests/test_corpus_service.py  -> tests/corpus/test_service.py
```

Move LLM tests:

```text
tests/test_llm_client.py -> tests/llm/test_client.py
```

Move service tests:

```text
tests/test_actor_service.py    -> tests/services/test_actor.py
tests/test_take_manager.py     -> tests/services/test_take.py
tests/test_rehearsal.py        -> tests/services/test_rehearsal.py
tests/test_session_service.py  -> tests/services/test_session.py
tests/test_producer_agent.py   -> tests/services/test_producer.py
```

Move Streamlit UI tests:

```text
tests/test_char_lab_app.py             -> tests/streamlit/test_app.py
tests/test_char_lab_components.py      -> tests/streamlit/test_components.py
tests/test_char_lab_session_builder.py -> tests/streamlit/test_session_builder.py
tests/test_char_lab_state.py           -> tests/streamlit/test_state.py
```

Move script tests:

```text
tests/test_run_experiment.py      -> tests/scripts/test_run_experiment.py
tests/test_run_producer_agent.py  -> tests/scripts/test_run_producer_agent.py
tests/test_run_session.py         -> tests/scripts/test_run_session.py
```

Leave root tests:

```text
tests/test_models.py
tests/test_config.py
tests/test_runtime_logging.py
tests/test_run_logger.py
tests/test_logging_controls.py
```

`test_logging_controls.py` stays at the root because it spans Streamlit and all
CLI entrypoints.

## Verification

After moving files, run the normal workflow:

```powershell
ruff format .
pytest -q
ruff check .
pyright
```

If any tests or scripts reference old test paths explicitly, update those path
references only. Do not change test intent.

## Risks

The main risk is hidden path coupling in tests, docs, or future plans. Use `rg`
to search for old test filenames after the move and update only current
project-facing references.

Pytest should discover nested test files with the existing `pytest.ini`; no
configuration change is expected.
