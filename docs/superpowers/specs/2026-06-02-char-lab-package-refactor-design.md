# Char Lab Package Refactor Design

## Status

Approved design direction for phase-1 implementation planning.

## Summary

Rename the core Python package from `storylab.rag_lab` to `char_lab` and
regroup modules into a mostly horizontal structure. Keep the Streamlit UI and
CLI scripts as separate entrypoints that import the core package.

Use a pragmatic compromise:

- shared primitives stay at the `char_lab` package root;
- `corpus/` becomes a focused package because it has enough internal mechanics;
- `llm/` contains provider/client construction;
- `services/` contains runtime workflow services;
- tests remain in their current locations for phase 1, with imports updated.

This is a structure/import refactor only. It must not change session behavior,
rehearsal behavior, prompt formatting, experiment operation names, JSON schemas,
logging semantics, or UI behavior.

## Goals

- Remove the obsolete `rag_lab` package name.
- Rename the core package to `char_lab`.
- Include scripts and Streamlit import updates in the refactor.
- Keep the UI clearly separated from core runtime logic.
- Give corpus code a cleaner internal boundary.
- Document the new package layout and terminology in `README.md` and
  `AGENTS.MD`.
- Avoid premature vertical slicing for rehearsal, actors, takes, sessions, and
  ProducerAgent.
- Keep the phase-1 diff focused on package layout and import paths.

## Non-Goals

- No behavior changes.
- No model or class renames.
- No JSON schema changes.
- No prompt file changes.
- No experiment operation-name changes.
- No test-folder reorganization in phase 1.
- No new compatibility layer unless implementation discovers a low-risk need.
- No broad `ContextManager`, heavy context builder, actor tools, item inventory,
  item ownership, or item-location behavior.

## Current Structure

The current package is mostly horizontal:

```text
storylab/
  rag_lab/
    models.py
    config.py
    runtime_logging.py
    async_limits.py
    llm_client.py
    corpus_service.py
    corpus_registry.py
    corpus_cleaner.py
    embeddings.py
    rehearsal.py
    actor_service.py
    take_manager.py
    session_service.py
    producer_agent.py
```

Separate entrypoints already exist:

```text
char_lab_streamlit/
scripts/
tests/
```

The code is not a good fit for strict vertical slicing. Rehearsal, actor turns,
takes, sessions, and ProducerAgent all share the same session models and runtime
flow. Splitting each into independent vertical packages would add ceremony
without creating true independence.

Corpus is different. Corpus code already includes ingestion, cleaning, registry
metadata, embeddings, Chroma index access, retrieval, and locking behavior. It
has enough internal detail to deserve a package boundary.

## Selected Structure

Phase 1 should produce this core package shape:

```text
char_lab/
  __init__.py
  models.py
  config.py
  runtime_logging.py
  async_limits.py

  llm/
    __init__.py
    client.py

  corpus/
    __init__.py
    service.py
    registry.py
    cleaner.py
    embeddings.py

  services/
    __init__.py
    rehearsal.py
    actor.py
    take.py
    session.py
    producer.py
```

Keep these separate:

```text
char_lab_streamlit/
scripts/
tests/
```

Use empty `__init__.py` files to make package boundaries explicit and keep
pytest, Pyright, scripts, and Streamlit imports predictable. Do not add broad
re-exports unless a concrete implementation need appears.

## Component Boundaries

`models.py` owns the shared Pydantic data contracts and validation invariants.
It should not import from services, corpus, LLM, scripts, or UI modules.

`config.py` owns settings loading and settings merging. It should not own
runtime workflow behavior.

`runtime_logging.py` and `async_limits.py` are shared runtime utilities. They
should stay free of session orchestration.

`llm/client.py` owns model/client construction helpers. It should not assemble
session, rehearsal, or actor prompts.

`corpus/` owns corpus ingestion, source cleaning, corpus registry metadata,
embedding selection, vector-store access, and retrieval. It should not depend
on rehearsal, session, take, ProducerAgent, scripts, or UI modules.

`services/` owns runtime workflow orchestration:

- `rehearsal.py`: pre-read query generation, retrieval coordination, post-read
  instruction generation.
- `actor.py`: actor prompt assembly, model invocation, and actor-turn parsing.
- `take.py`: sequential actor-turn generation for a take.
- `session.py`: session load/save, rehearsal startup, take startup, and status
  transitions.
- `producer.py`: tool-enabled ProducerAgent wrapper and runtime tool events.

`scripts/` should remain thin CLI entrypoints.

`char_lab_streamlit/` should remain UI state, rendering, and event display. It
may import core services and models, but core modules must not import the UI.

## Documentation Updates

Phase 1 should update project-facing documentation alongside the import move.

`README.md` should describe the new `char_lab` package layout at a practical
level and update any stale `storylab.rag_lab` references, script descriptions,
or setup examples affected by the rename.

`AGENTS.MD` should be updated so future agents follow the new package
boundaries. It should name `char_lab` as the core package, keep
`char_lab_streamlit/` as the separate UI package, and preserve the rule that
core modules must not import UI modules.

These documentation updates should explain the new structure; they should not
introduce new architecture requirements beyond this spec.

## Dependency Rules

Allowed dependency direction:

```text
char_lab_streamlit/ -> char_lab
scripts/            -> char_lab
tests/              -> char_lab, scripts, char_lab_streamlit
services/           -> models, config, runtime_logging, async_limits, llm, corpus
corpus/             -> models, config, async_limits, runtime_logging
llm/                -> config
models.py           -> standard library and Pydantic only
```

Avoid reverse imports from core package modules into scripts or Streamlit.

## Phase-1 Scope

Do:

- create the `char_lab` package;
- move the current `storylab/rag_lab` modules into the selected structure;
- update imports in core code, scripts, Streamlit code, and tests;
- keep existing test file locations;
- update `README.md`, `AGENTS.MD`, and package references in docs where needed
  for consistency;
- run the normal verification workflow.

Do not:

- reorganize tests into folders;
- rename domain classes or fields;
- alter saved-session compatibility logic;
- alter experiment input/output wrappers;
- alter prompt file loading or message roles;
- change runtime logging payload content except for natural logger-name changes;
- change Streamlit UI behavior.

## Test Strategy

Phase 1 should update existing tests in place. The important signal is that the
same behavior still passes under the new import paths.

Normal verification:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
ruff check .
pyright
```

If implementation changes any package discovery or script path setup, include
targeted checks for the affected scripts. Test-folder mirroring can be a later
cleanup after the package structure has stabilized.

## Risks

Import churn is the main risk. Use mechanical, reviewable changes and avoid
mixing behavior edits into the package move.

Script execution can be sensitive to `sys.path` setup. Preserve the existing
entrypoint pattern unless the new package layout makes a smaller equivalent
necessary.

Pyright may expose stale imports in docs, tests, or Streamlit modules after the
move. Fix those imports directly rather than adding broad re-export shims.

Existing generated run/session artifacts may contain old package names only if
they stored Python import paths. Current JSON models should not require package
paths, so saved-session schemas should remain compatible.

## Approval Notes

The approved design is: root-level shared primitives, plus grouped `llm/`,
`corpus/`, and `services/`, with Streamlit kept separate. Phase 1 updates
imports and package layout only; test-folder reorganization is out of scope.
