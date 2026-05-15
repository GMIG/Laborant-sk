# Universal Experiment Runner Design

## Goal

Replace stale `run_*.py` experiment scripts with one controlled experiment runner.

One runner invocation is one experiment. It ingests experiment input, calls exactly
one approved StoryLab service operation, and writes one experiment output JSON file.

Backward compatibility with old runner payloads is not required.

## Terminology

An **experiment input** is either:

- a raw JSON domain object
- an experiment output JSON produced by a previous experiment

When an experiment output is used as input, only its `result` field is used as the
service input. Experiment metadata never flows into service calls.

An **experiment output** is a JSON wrapper that records run metadata, resolved
inputs, runtime settings, and the raw domain result object.

The reusable object is always stored at:

```text
result
```

## Runner Surface

Create one script:

```text
scripts/run_experiment.py
```

The script accepts a controlled function name and one input JSON file:

```powershell
python scripts/run_experiment.py generate_post_read_instruction --input input.json
```

The function name is resolved through an explicit registry. The runner must not
use unrestricted `getattr` dispatch against service objects.

Approved experiment functions:

- `generate_pre_read_query`
- `retrieve_rehearsal_fragments`
- `generate_post_read_instruction`
- `generate_turn`
- `run_take`

## Input Shape

Each input file is a small JSON object whose keys map to the selected experiment
function's arguments. Values may be inline raw JSON objects or paths to JSON files.

Example:

```json
{
  "actor": "inputs/actor_anna.json",
  "scene": "inputs/scene_room.json",
  "llm_settings": "inputs/post_read_llm.json",
  "fragments": "runs/experiments/20260515T120000Z_a1b2c3d4_fragments.json"
}
```

The runner resolves each value as follows:

1. If the value is a path string, load that JSON file.
2. If the loaded value is an experiment output, use only its `result`.
3. Otherwise use the loaded value as a raw object.
4. If the original value is an inline JSON object or list, use it directly.
5. Validate the resolved value with the expected Pydantic type.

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

## Output Shape

Every experiment writes one JSON object:

```json
{
  "experiment_version": 1,
  "experiment_id": "exp_a1b2c3d4",
  "operation": "generate_post_read_instruction",
  "timestamp": "2026-05-15T12:30:12Z",
  "result_type": "ActorRehearsalInstruction",
  "input_sources": {},
  "input": {},
  "runtime": {},
  "result": {}
}
```

`input` stores the fully resolved raw JSON data used by the service call. It does
not store only file paths.

`input_sources` stores provenance for values loaded from files:

```json
{
  "actor": {
    "path": "inputs/actor_anna.json",
    "kind": "raw_object"
  },
  "fragments": {
    "path": "runs/experiments/20260515T120000Z_abcd_fragments.json",
    "kind": "experiment_output",
    "source_experiment_id": "exp_abcd",
    "source_operation": "retrieve_rehearsal_fragments"
  }
}
```

`runtime` stores only settings that affected the operation. It must not duplicate
prompt paths outside LLM settings.

For LLM-backed single-call operations, `runtime` includes:

```json
{
  "llm_settings": {
    "model": "provider/model",
    "temperature": 0.2,
    "max_tokens": 800,
    "prompt_path": "prompts/rehearsal_post_read_json.md",
    "reasoning": null
  }
}
```

For `run_take`, `runtime` includes one resolved settings object per actor:

```json
{
  "llm_settings_by_actor": {
    "anna": {},
    "vronsky": {}
  }
}
```

For retrieval, `runtime` includes retrieval details that affected execution:

```json
{
  "retrieval": {
    "top_k": 3,
    "corpus_id": "anna-karenina"
  }
}
```

`result` stores the raw Pydantic result object:

- `RehearsalQuery`
- list of `RetrievedChunk`
- `ActorRehearsalInstruction`
- `ActorTurn`
- `TakeResult`

## Filename Convention

Experiment outputs are written under a common experiments run directory unless a
caller provides an output directory.

Filename format:

```text
<timestamp>_<unique_stamp>_<result_id>.json
```

Example:

```text
20260515T123012Z_a1b2c3d4_instruction_123.json
```

If the result has no natural id field, use the experiment id as the final segment.

## Implementation Principles

The runner is a thin adapter. It must reuse existing domain services:

- `RehearsalService.generate_pre_read_query`
- `RehearsalService.retrieve_rehearsal_fragments`
- `RehearsalService.generate_post_read_instruction`
- `ActorService.generate_turn`
- `TakeManager.run_take`

The runner must not duplicate prompt construction, retrieval logic, actor-turn
parsing, or take orchestration.

Resolved LLM settings should be captured by using existing resolver methods:

- `RehearsalService.resolve_pre_read_llm_settings`
- `RehearsalService.resolve_post_read_llm_settings`
- `ActorService.resolve_turn_llm_settings`

For `run_take`, resolve actor turn settings for each actor using the same
`ActorService` instance that the `TakeManager` uses.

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

- raw object JSON inputs are validated and passed to the right service method
- previous experiment output inputs contribute only their `result`
- output JSON includes `input`, `input_sources`, `runtime`, and `result`
- resolved LLM settings include the prompt path in `runtime.llm_settings`
- `run_take` records `runtime.llm_settings_by_actor`
- output filenames include timestamp, unique stamp, and result id
- unknown function names are rejected
- stale runner scripts and stale runner tests are gone

