# Simplified Experiment Runner Design

## Goal

Replace stale `run_*.py` experiment scripts with one controlled experiment runner
and five full input templates.

One runner invocation is one experiment. It loads one experiment input JSON file,
calls one approved StoryLab service operation, and writes one experiment output
JSON file.

Backward compatibility with old runner payloads is not required.

## Runner Surface

Create one script:

```text
scripts/run_experiment.py
```

The script accepts a controlled function name and one input file:

```powershell
python scripts/run_experiment.py generate_pre_read_query --input experiment_input_templates/generate_pre_read_query_input.json
```

The function name is resolved through an explicit registry. The runner must not
use unrestricted `getattr` dispatch against service objects.

Approved experiment functions:

- `generate_pre_read_query`
- `retrieve_rehearsal_fragments`
- `generate_post_read_instruction`
- `generate_turn`
- `run_take`

## Input Templates

Create only these input templates:

```text
experiment_input_templates/generate_pre_read_query_input.json
experiment_input_templates/retrieve_rehearsal_fragments_input.json
experiment_input_templates/generate_post_read_instruction_input.json
experiment_input_templates/generate_turn_input.json
experiment_input_templates/run_take_input.json
```

Do not create separate object templates such as `actor_config.json`,
`scene.json`, or `llm_settings.json`.

Each template is a complete experiment input envelope for one operation. Objects
inside the input file are raw JSON forms of `models.py` objects, primitives, or
lists/dictionaries containing those values.

## Raw JSON Rule

If an object is loaded or saved, it must be raw JSON:

- raw JSON form of a model from `storylab/rag_lab/models.py`
- primitive JSON value such as string, integer, boolean, or null
- list or dictionary containing raw JSON model values or primitives

Do not wrap domain objects with extra object-level metadata. The only wrapper is
the top-level experiment output file.

Example raw `ActorConfig`:

```json
{
  "actor_id": "anna",
  "character_name": "Anna",
  "based_on_character": "Anna Karenina",
  "source_corpus_id": "anna-karenina",
  "llm_settings": null
}
```

Do not save it as:

```json
{
  "type": "ActorConfig",
  "data": {
    "actor_id": "anna"
  }
}
```

## Experiment Input References

An experiment input field may contain either an inline raw value or a reference
to a previous experiment output.

Plain path string references to previous experiment outputs are allowed:

```json
{
  "query_plan": "runs/experiments/previous_experiment_output.json"
}
```

If the referenced file is an experiment output, the runner uses only its
`result` field.

Do not use separate raw object files such as actor, scene, or LLM settings JSON
files. The only standalone experiment inputs are the five operation input
templates.

To use a previous experiment's saved input value, the input file must explicitly
select it:

```json
{
  "actor": {
    "from_experiment_output": "runs/experiments/previous_experiment_output.json",
    "select": "input.actor"
  },
  "query_plan": {
    "from_experiment_output": "runs/experiments/previous_experiment_output.json",
    "select": "result"
  }
}
```

Supported selectors:

- `result`
- `input.<field_name>`

There is no inherit-all mechanism. Every reused value from a previous
experiment output must be selected explicitly.

The runner rejects missing files, missing selectors, unsupported selector shapes,
and selected values that do not validate against the expected type for the
current operation argument.

## Function Inputs

`generate_pre_read_query` accepts:

- `actor`: `ActorConfig`
- `scene`: `Scene`
- `llm_settings`: optional `LLMSettings`

`retrieve_rehearsal_fragments` accepts:

- `actor`: `ActorConfig`
- `query_plan`: `RehearsalQuery`
- `top_k`: optional integer

`generate_post_read_instruction` accepts:

- `actor`: `ActorConfig`
- `scene`: `Scene`
- `fragments`: list of `RetrievedChunk`
- `llm_settings`: optional `LLMSettings`

`generate_turn` accepts:

- `actor`: `ActorConfig`
- `instruction`: `ActorRehearsalInstruction`
- `scene`: optional `Scene`
- `recent_dialogue`: optional list of `RecentDialogueEntry`
- `llm_settings`: optional `LLMSettings`
- `director_instruction`: optional string, default empty

`run_take` accepts:

- `actors`: list of `ActorConfig`
- `instructions`: list of `ActorRehearsalInstruction`
- `scene`: `Scene`
- `max_turns`: integer
- `actor_llm_settings`: optional object keyed by actor id with `LLMSettings` values
- `director_instruction`: optional string, default empty

## Experiment Output

Every run writes one experiment output JSON file. Output filenames end with
`_output.json`.

Filename format:

```text
<timestamp>_<unique_stamp>_<operation>_output.json
```

Example:

```text
20260515T123012Z_a1b2c3d4_generate_pre_read_query_output.json
```

The output JSON shape is:

```json
{
  "experiment_version": 1,
  "experiment_id": "exp_a1b2c3d4",
  "operation": "generate_pre_read_query",
  "timestamp": "2026-05-15T12:30:12Z",
  "input": {},
  "result": {},
  "settings": {}
}
```

`input` stores the fully resolved raw values passed to the service method. If an
input field referenced another experiment output, `input` stores the selected
raw value, not the reference object.

`result` stores the raw service result:

- `RehearsalQuery`
- list of `RetrievedChunk`
- `ActorRehearsalInstruction`
- `ActorTurn`
- `TakeResult`

`settings` stores the loaded `Settings` model as raw JSON so the experiment is
reviewable and reproducible. Secret values must not be written. In particular,
`openrouter_api_key` must be omitted or saved as `null`.

There is no `runtime` field. The runner records what it loaded and what it
passed. Domain services do not change to report resolved runtime metadata.

## Input Template Shapes

`generate_pre_read_query_input.json`:

```json
{
  "actor": {
    "actor_id": "anna",
    "character_name": "Anna",
    "based_on_character": "Anna Karenina",
    "source_corpus_id": "anna-karenina",
    "llm_settings": null
  },
  "scene": {
    "scene_id": "room-after-party",
    "description": "Anna and Vronsky speak privately after a public slight.",
    "stage_description": null,
    "surroundings": "A quiet room away from the guests.",
    "premise": "Anna wants composure, but the conversation pressures her toward honesty.",
    "initial_conversation_item": "the public slight",
    "constraints": [
      "Keep the exchange tense and restrained."
    ]
  },
  "llm_settings": null
}
```

`retrieve_rehearsal_fragments_input.json`:

```json
{
  "actor": {
    "from_experiment_output": "runs/experiments/previous_generate_pre_read_query_output.json",
    "select": "input.actor"
  },
  "query_plan": "runs/experiments/previous_generate_pre_read_query_output.json",
  "top_k": 3
}
```

`generate_post_read_instruction_input.json`:

```json
{
  "actor": {
    "from_experiment_output": "runs/experiments/previous_retrieve_rehearsal_fragments_output.json",
    "select": "input.actor"
  },
  "scene": {
    "from_experiment_output": "runs/experiments/previous_generate_pre_read_query_output.json",
    "select": "input.scene"
  },
  "fragments": "runs/experiments/previous_retrieve_rehearsal_fragments_output.json",
  "llm_settings": null
}
```

`generate_turn_input.json`:

```json
{
  "actor": {
    "from_experiment_output": "runs/experiments/previous_generate_post_read_instruction_output.json",
    "select": "input.actor"
  },
  "instruction": "runs/experiments/previous_generate_post_read_instruction_output.json",
  "scene": {
    "from_experiment_output": "runs/experiments/previous_generate_post_read_instruction_output.json",
    "select": "input.scene"
  },
  "recent_dialogue": [],
  "llm_settings": null,
  "director_instruction": ""
}
```

`run_take_input.json`:

```json
{
  "actors": [
    {
      "actor_id": "anna",
      "character_name": "Anna",
      "based_on_character": "Anna Karenina",
      "source_corpus_id": "anna-karenina",
      "llm_settings": null
    },
    {
      "actor_id": "vronsky",
      "character_name": "Vronsky",
      "based_on_character": "Vronsky",
      "source_corpus_id": "anna-karenina",
      "llm_settings": null
    }
  ],
  "instructions": [
    {
      "from_experiment_output": "runs/experiments/anna_generate_post_read_instruction_output.json",
      "select": "result"
    },
    {
      "from_experiment_output": "runs/experiments/vronsky_generate_post_read_instruction_output.json",
      "select": "result"
    }
  ],
  "scene": {
    "from_experiment_output": "runs/experiments/anna_generate_post_read_instruction_output.json",
    "select": "input.scene"
  },
  "max_turns": 4,
  "actor_llm_settings": null,
  "director_instruction": ""
}
```

## Implementation Principles

The runner is a thin adapter. It must reuse existing domain services:

- `RehearsalService.generate_pre_read_query`
- `RehearsalService.retrieve_rehearsal_fragments`
- `RehearsalService.generate_post_read_instruction`
- `ActorService.generate_turn`
- `TakeManager.run_take`

The runner must not duplicate prompt construction, retrieval logic, actor-turn
parsing, or take orchestration.

The runner should instantiate services with the loaded `Settings` object and
pass typed inputs into the existing methods.

## Removal Scope

Remove stale runner scripts:

- `scripts/run_pre_read.py`
- `scripts/run_retrieval.py`
- `scripts/run_post_read.py`
- `scripts/run_rehearsal_instruction.py`
- `scripts/run_actor_turn.py`
- `scripts/run_take.py`
- `scripts/run_preset_rehearsal_and_take.py`
- `scripts/run_rag_lab.py`

Remove their corresponding `tests/test_run_*.py` tests.

Keep `scripts/ingest_corpus.py`; corpus ingestion remains a separate setup
command.

## Testing

Add focused tests for the new runner:

- raw inline input values are validated and passed to the right service method
- plain path references to experiment outputs use only `result`
- explicit selectors can load `result` and `input.<field_name>`
- unsupported selectors are rejected
- output JSON includes `input`, `result`, and sanitized `settings`
- output filenames end with `_output.json`
- unknown function names are rejected
- only the five operation input templates are created
- stale runner scripts and stale runner tests are gone
