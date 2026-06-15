# Monorepo Package Split Design

## Goal

Split the workspace into explicit installable packages while keeping one
monorepo. The first target is to separate Labrat and the toy math domain from
Character Lab so neither package imports Character Lab just to use generic LLM,
settings, or runtime helpers.

The split should make ownership and dependency direction clear:

```text
lab-core
  shared infrastructure used by more than one package

labrat-sk
  Labrat planner, manifest, graph, checker, runner, analyser, and workflow

toy-math-domain
  small arithmetic domain used as Labrat's default/demo domain

char-lab
  Character Lab models, corpus services, rehearsal/take services, and UIs
```

This is a package split, not a repo split. The packages remain in this
repository and are tested together.

## Non-Goals

- Do not move packages to separate repositories in this stage.
- Do not publish packages to PyPI or a private package index.
- Do not redesign Labrat's planner, graph, report flow, or Streamlit UI.
- Do not redesign Character Lab domain behavior.
- Do not make toy math depend on Labrat internals.
- Do not introduce a plugin registry for external domains yet.
- Do not change model provider behavior unless required by the import split.

## Current Coupling To Remove

Labrat and toy math currently depend on `char_lab` for infrastructure that is
not Character Lab specific.

Examples:

```python
from char_lab.config import Settings, load_settings, merge_llm_settings
from char_lab.llm.client import build_chat_model
from char_lab.models import LLMSettings
from char_lab.runtime_logging import invocation_config
```

This creates the wrong ownership signal. Character Lab becomes the accidental
owner of generic provider dispatch, generic LLM settings, project root lookup,
and invocation logging.

The package split should move those generic pieces into a neutral package and
leave Character Lab as a consumer.

## Package Layout

Use a `packages/` directory with one package root per installable project:

```text
packages/
  lab-core/
    pyproject.toml
    src/lab_core/

  labrat-sk/
    pyproject.toml
    src/labrat_sk/
    src/labrat_streamlit/

  toy-math-domain/
    pyproject.toml
    src/toy_math_domain/

  char-lab/
    pyproject.toml
    src/char_lab/
    src/char_lab_streamlit/
    src/char_lab_session_viewer/
```

Keep repository-level files for local development:

```text
pyproject.toml or workspace config
requirements.txt
pytest.ini
pyrightconfig.json
ruff.toml
settings.json
prompts/
docs/
tests/
```

The first implementation may keep tests in the top-level `tests/` directory to
avoid a large test move. Package-specific tests can move later if needed.

## Dependency Rules

Allowed dependencies:

```text
char-lab -> lab-core
toy-math-domain -> lab-core
labrat-sk -> lab-core
labrat-sk -> toy-math-domain for the default/demo domain
```

Forbidden dependencies:

```text
lab-core -> char-lab
lab-core -> labrat-sk
lab-core -> toy-math-domain
toy-math-domain -> labrat-sk
toy-math-domain -> char-lab
labrat-sk -> char-lab
char-lab -> labrat-sk
```

The default Labrat app may keep a dependency on `toy-math-domain` because the
current product experience is hardwired to that demo domain. The Labrat core
contracts should still treat domains through `DomainRuntime`, registries, and
manifest objects rather than through Character Lab objects.

## Package Responsibilities

### `lab-core`

Own generic infrastructure:

- `LLMSettings`
- provider constants such as OpenRouter and Ollama base URLs
- `find_project_root`
- shared settings merge helpers such as `merge_llm_settings`
- generic path resolution helpers if they are used across packages
- `build_chat_model`
- OpenRouter client caching
- direct Ollama chat model support
- generic invocation logging helpers such as `duration_ms` and
  `invocation_config`

`lab-core` must not know about actors, scenes, corpora, Labrat sessions, toy
arithmetic models, or experiment manifests.

### `toy-math-domain`

Own the arithmetic domain:

- `ArithmeticOperation`
- `ProblemPresentation`
- `MathModelResult`
- evaluators
- prompt builder
- `run_math_model`
- `LABRAT_MODELS`
- `LABRAT_FUNCTIONS`
- `LABRAT_DOMAIN_DESCRIPTION`

`toy-math-domain` may call `lab_core.llm.client.build_chat_model` to execute
the configured model. It must not import `char_lab` or `labrat_sk`.

### `labrat-sk`

Own Labrat:

- domain runtime contracts
- manifest generation and annotation overlay merge
- planner prompt and planner client
- planner graph and planner tools
- statistic functions
- script checker and script runner
- analyser/report workflow
- Streamlit Labrat shell

`labrat-sk` should import `toy_math_domain` only in the default domain loader.
All other Labrat code should work with `DomainRuntime` and model/function
registries.

### `char-lab`

Own Character Lab:

- corpus ingestion and retrieval services
- actor, rehearsal, take, producer, and session services
- Character Lab data models
- Character Lab Streamlit UI
- session viewer UI/runtime

Character Lab should use `lab-core` for generic LLM dispatch and settings
models. It should not own generic infrastructure used by Labrat or toy math.

## Import Transition

The import transition should be mechanical and behavior-preserving.

Examples:

```python
from char_lab.models import LLMSettings
```

becomes:

```python
from lab_core.models import LLMSettings
```

```python
from char_lab.llm.client import build_chat_model
```

becomes:

```python
from lab_core.llm.client import build_chat_model
```

```python
from char_lab.config import find_project_root, merge_llm_settings
```

becomes:

```python
from lab_core.config import find_project_root, merge_llm_settings
```

Compatibility aliases inside `char_lab` are allowed temporarily only if they
reduce migration risk. New code should import from `lab_core` directly.

## Settings Design

`lab-core` should not own all application settings. It should own only generic
provider and LLM settings primitives.

Keep app-specific settings in their app package:

- `char_lab.config.Settings` remains Character Lab specific.
- `labrat_sk.settings.LabratSettings` remains Labrat specific.
- toy math can use a small local runtime settings loader or accept injected
  provider settings if that keeps the dependency simple.

Shared config helpers can live in `lab_core.config`:

- project root discovery
- JSON payload loading helpers if reused
- LLM settings merge and prompt path resolution helpers
- provider base URL defaults

Do not force Character Lab fields such as corpora paths, rehearsal limits, or
actor-turn defaults into Labrat or toy math.

## Build And Install Model

Use editable installs during local development:

```powershell
.venv\Scripts\python.exe -m pip install -e packages\lab-core
.venv\Scripts\python.exe -m pip install -e packages\toy-math-domain
.venv\Scripts\python.exe -m pip install -e packages\labrat-sk
.venv\Scripts\python.exe -m pip install -e packages\char-lab
```

The root `requirements.txt` can remain as the convenience development install
surface for now. Package `pyproject.toml` files should declare the direct
runtime dependencies for each package so imports are not accidentally satisfied
only by the monorepo checkout.

## Documentation Migration

Documentation should move more conservatively than source code. The package
split must not break project-root discovery, historical implementation records,
or architecture diagrams that already have useful locations.

Keep root-level control documents stable:

- Keep root `AGENTS.MD`. Current project-root discovery uses `AGENTS.MD` or
  `AGENTS.md`, so moving it would be a behavior change.
- Keep root `README.md`, but revise it into a monorepo overview and quickstart.
- Keep repository-level setup, verification, and workspace commands in the root
  README.

Add package-owned documentation after package roots exist:

```text
packages/
  lab-core/README.md
  labrat-sk/README.md
  toy-math-domain/README.md
  char-lab/README.md
```

Package READMEs should explain the package purpose, public imports, local test
commands, and dependency rules. They should not duplicate the full root setup
guide.

Package-local `AGENTS.MD` files are optional. Add them only when a package has
real local rules that differ from the root instructions. The existing
`char_lab/AGENTS.MD` should move with the Character Lab package when source
trees move.

Treat `docs/superpowers/specs/` and `docs/superpowers/plans/` as historical
records. Do not move old specs or plans just to sort them. They contain dated
paths and implementation context that should remain stable. Instead, add sorted
indexes:

```text
docs/superpowers/specs/INDEX.md
docs/superpowers/plans/INDEX.md
```

The indexes should group records by topic:

- `char-lab`
- `labrat`
- `toy-math-domain`
- `lab-core / infrastructure`
- `tests / repository organization`
- `archived or superseded`

When a historical spec or plan has outdated paths, the index can label it as
superseded. Do not rewrite historical records unless they are active current
instructions.

Keep Mermaid `.mmd` diagrams stable in the first package split. Existing
Character Lab diagrams already live under `docs/char_lab/`; keep them there
until after package imports and package metadata are stable. If they move later
to `packages/char-lab/docs/`, update all references in one focused docs-only
commit.

Labrat architecture docs already live under `docs/labrat/`. Keep them there in
the first split, then decide separately whether they should move to
`packages/labrat-sk/docs/`.

Add documentation checks to the migration:

- run `rg` for moved source paths after each phase;
- update current docs and READMEs when paths change;
- leave historical superpowers references untouched unless the file is an active
  implementation plan;
- add an index entry for each new or moved design/plan record.

## Migration Phases

### Phase 1: Extract `lab-core`

Create the package and move only generic infrastructure:

- `LLMSettings`
- generic provider settings constants
- `build_chat_model`
- OpenRouter and Ollama chat helpers
- runtime invocation logging helpers
- shared merge/path/root helpers

Update imports in Character Lab, Labrat, toy math, and tests.

This phase removes `labrat_sk -> char_lab` and `toy_math_domain -> char_lab`
infrastructure imports.

### Phase 2: Add package metadata

Add package-level `pyproject.toml` files and editable install instructions.
Keep source files in place only if the first phase needs to stay small, but the
target layout is `packages/*/src/*`.

This phase makes package dependencies explicit.

### Phase 3: Add documentation indexes and package READMEs

Create package README files for package-level ownership and commands. Convert
the root README into a monorepo overview that links to package READMEs. Add
sorted `docs/superpowers` index files without moving historical specs or plans.

This phase makes documentation navigable before path-heavy source moves.

### Phase 4: Move source trees

Move source packages into `packages/*/src/`:

- `char_lab`, `char_lab_streamlit`, `char_lab_session_viewer`
- `labrat_sk`, `labrat_streamlit`
- `toy_math_domain`
- `lab_core`

Update test import configuration, pyright paths, Streamlit entry commands, and
documentation references.

Keep root `AGENTS.MD`, `docs/superpowers`, `docs/char_lab`, and `docs/labrat`
in place during this phase unless a focused docs-only follow-up explicitly
moves them.

### Phase 5: Tighten boundaries

Add checks or tests that fail if forbidden imports appear. A focused test can
scan package source files for forbidden import prefixes.

Examples:

- `labrat_sk` must not import `char_lab`.
- `toy_math_domain` must not import `char_lab` or `labrat_sk`.
- `lab_core` must not import app packages.

## Testing

Add or update tests for:

- `lab_core.models.LLMSettings` behavior.
- `lab_core.config.merge_llm_settings`.
- `lab_core.llm.client.build_chat_model` provider dispatch.
- Character Lab settings still load existing `settings.json` values.
- Labrat settings still load `labrat` settings and reject unsupported planner
  providers.
- Toy math runner still invokes the selected provider through the shared client.
- Labrat planner and analyser still invoke configured chat models.
- Forbidden import scan for the package dependency rules.
- Root README links to package READMEs.
- Superpowers spec and plan indexes include the current package split records.
- Current docs do not point to moved source paths after each source move.

Run at minimum:

```powershell
.venv\Scripts\python.exe -m pytest tests\llm tests\labrat_sk tests\toy_math_domain -q
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\pyright.exe
git diff --check
```

For documentation path checks, run targeted searches after source moves:

```powershell
rg -n "char_lab/|char_lab_streamlit/|char_lab_session_viewer/|labrat_sk/|labrat_streamlit/|toy_math_domain/" README.md AGENTS.MD docs
```

Expected result: current root/package docs should use the new package paths or
explicitly describe legacy history. Historical files under `docs/superpowers`
may still contain old paths.

## Error Handling And Compatibility

The split should preserve runtime behavior. If a package cannot load settings,
construct a chat model, or find a prompt, it should fail with the same class of
clear errors as before.

During migration, compatibility aliases are acceptable for one phase if needed.
They should be documented and removed after all internal imports use
`lab_core`.

Avoid broad rewrites while moving code. First make imports and package metadata
correct, then improve package APIs only where the split exposes a real coupling
problem.

## Done Criteria

- `labrat_sk` has no imports from `char_lab`.
- `toy_math_domain` has no imports from `char_lab` or `labrat_sk`.
- `lab_core` has no imports from app/domain packages.
- Character Lab imports shared LLM/config helpers from `lab_core`.
- Package metadata declares direct dependencies.
- Root `AGENTS.MD` remains at the repository root unless project-root discovery
  is deliberately changed.
- Root README links to package READMEs and no longer describes Character Lab as
  the whole repository.
- Package READMEs exist for `lab-core`, `labrat-sk`, `toy-math-domain`, and
  `char-lab`.
- `docs/superpowers/specs/INDEX.md` and `docs/superpowers/plans/INDEX.md`
  categorize historical records without moving them.
- Mermaid diagrams under `docs/char_lab` remain reachable or are moved in a
  focused docs-only change with references updated.
- Existing focused Labrat, toy math, LLM, and Character Lab tests pass.
- Full test, ruff, pyright, and whitespace checks pass or any unrelated
  pre-existing failures are documented.
- Documentation shows the new package layout and editable install workflow.
