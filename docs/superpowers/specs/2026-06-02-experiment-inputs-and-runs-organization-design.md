# Experiment Inputs And Runs Organization Design

## Status

Approved design direction for implementation planning.

## Summary

Move curated, source-controlled experiment inputs and saved-session examples
under `examples/`. Treat `runs/` as local generated output and ignore new run
artifacts by default.

Selected structure:

```text
examples/
  experiment_input_templates/
    generate_pre_read_query_input.json
    retrieve_rehearsal_fragments_input.json
    generate_post_read_instruction_input.json
    generate_turn_input.json
    run_take_input.json

  experiment_inputs/
    generate_pre_read_query_input_fekla.json
    retrieve_rehearsal_fragments_input_fekla.json
    generate_post_read_instruction_input_fekla.json
    ...
    run_take_input.json

  sessions/
    sample_runtime_session.json
    sample_rehearsal_and_take.json

runs/
  experiments/   # generated, ignored
  sessions/      # generated, ignored
```

This keeps examples committed and reviewable while preventing routine generated
outputs from making the working tree noisy.

## Goals

- Put every curated reusable input under `examples/`.
- Keep complete operation-envelope templates for every approved experiment
  operation.
- Keep named example experiment inputs separate from generic templates.
- Keep saved session examples under `examples/sessions/`.
- Treat `runs/experiments/` and `runs/sessions/` as generated local artifacts.
- Update README and AGENTS so future agents use the new paths.
- Preserve the experiment runner's existing operation names, input schema,
  output wrapper, and reference resolution behavior unless path defaults require
  a small documentation update.

## Non-Goals

- No change to the approved experiment operations.
- No separate object templates such as `actor_config.json`, `scene.json`, or
  `llm_settings.json`.
- No schema change for experiment inputs or outputs.
- No change to the output wrapper fields.
- No migration of corpus data into runs or examples.
- No scenario-centered hierarchy in this phase.
- No deletion of curated examples unless they are exact duplicates.

## Selected Approach

Use `examples/` as the single source-controlled home for reusable example
artifacts:

- `examples/experiment_input_templates/` contains generic operation templates.
- `examples/experiment_inputs/` contains named concrete experiment inputs.
- `examples/sessions/` contains saved session examples and presets.

Use `runs/` only for generated outputs:

- `runs/experiments/` contains experiment output wrappers from
  `scripts/run_experiment.py`.
- `runs/sessions/` contains runtime session JSON written by session and UI
  workflows.

New generated outputs should be ignored by git. If a generated output becomes a
useful example, copy or move a curated version into `examples/` with a stable,
descriptive filename.

## Input Rules

Experiment input templates remain complete operation envelopes. The template
files are:

```text
examples/experiment_input_templates/generate_pre_read_query_input.json
examples/experiment_input_templates/retrieve_rehearsal_fragments_input.json
examples/experiment_input_templates/generate_post_read_instruction_input.json
examples/experiment_input_templates/generate_turn_input.json
examples/experiment_input_templates/run_take_input.json
```

Named experiment inputs also remain complete operation envelopes. They may
reference previous experiment outputs using the existing reference rules:

- plain JSON path strings select the referenced output's `result`;
- explicit references may select only `result` or `input.<field_name>`;
- there is no inherit-all mechanism.

Do not add sidecar object templates.

## Output Rules

Experiment outputs stay under `runs/experiments/` and keep filenames ending in
`_output.json`.

Session outputs stay under `runs/sessions/`.

Both folders are generated local output folders. The repository may keep
placeholder files if needed to preserve empty directories, but routine generated
JSON files should not be tracked.

Outputs must continue to sanitize secrets. `openrouter_api_key` remains `null`
in experiment output settings.

## Documentation Updates

Update `README.md` examples and commands from:

```text
experiment_input_templates/<operation>_input.json
experiment_inputs/<name>.json
preset/<session>.json
```

to:

```text
examples/experiment_input_templates/<operation>_input.json
examples/experiment_inputs/<name>.json
examples/sessions/<session>.json
```

Update `AGENTS.MD` to state that experiment inputs live under `examples/`, and
generated outputs live under ignored `runs/` folders.

## Git Ignore Policy

Update `.gitignore` so generated run outputs are ignored:

```text
runs/experiments/*
!runs/experiments/.gitkeep
runs/sessions/*
!runs/sessions/.gitkeep
```

Keep existing corpus ignore rules.

## Verification

After implementation, run:

```powershell
ruff format .
pytest -q
ruff check .
pyright
```

Also run script help or targeted runner tests if CLI examples or default paths
change.

## Risks

The main risk is stale path references in examples, README, AGENTS, tests, or
old experiment inputs. Use `rg` to find references to moved folders and update
current project-facing paths.

Existing generated outputs may already be tracked. The implementation plan must
decide which existing run JSON files, if any, are curated examples and move them
to `examples/`; all other generated run JSON files should stop being tracked
only if that is explicitly included in the implementation scope.
