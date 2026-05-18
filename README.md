# StoryLab RAG Lab

StoryLab RAG Lab is the first reusable vertical slice for source-grounded literary scene experiments. It ingests a local text corpus, stores chunks in a persistent Chroma vector store, retrieves source fragments, generates post-read rehearsal instructions, injects those instructions into an actor prompt, and saves experiment logs.

This is not the full StoryLab app. It does not implement item inventory, prompt snapshots, or durable application-level project management. Current take support is a lightweight disposable runner for RAG Lab experiments, and `char_lab_streamlit` provides a small local UI over the runtime session services.

## Setup

Create and activate a local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Create a local `.env` from `.env.example` if you want model-backed generation:

```text
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=
```

Non-secret model, prompt, path, embedding, and rehearsal defaults live in
`settings.json`. Edit that file to choose default models and prompt files:

```json
{
  "llm": {
    "rehearsal_pre_read": {
      "model": "provider/model-name",
      "temperature": 0,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_pre_read_query.md",
      "reasoning": null
    },
    "rehearsal_post_read": {
      "model": "provider/model-name",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_post_read_json.md",
      "reasoning": null
    },
    "actor_turn": {
      "model": "provider/model-name",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    }
  }
}
```

Text generation steps require the relevant model settings and fail fast when they are missing. Corpus ingestion and retrieval still support deterministic local embeddings for smoke tests and offline development.

## Char Lab Streamlit UI

Run the local Streamlit UI from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run char_lab_streamlit\app.py
```

Streamlit prints a local URL, usually:

```text
http://localhost:8501
```

The UI starts with settings unlocked and no active runtime session. Edit the
left-panel settings, then click `Start session`. Starting a session creates a
fresh draft `CoreSession`, creates a new `ProducerAgent`, locks settings, and
clears any previous ProducerAgent chat or dialogue.

The left panel exposes the editable session configuration:

- session id, max turns, and rehearsal retrieval top-k
- two actor configs: actor id, character name, based-on character, corpus id, model, temperature, max tokens, prompt path, and reasoning JSON
- scene fields: scene id, description, stage description, surroundings, premise, initial conversation item, and constraints JSON
- optional director config

While settings are unlocked, the saved-session dropdown loads JSON files from
`runs/sessions/`. Selecting a saved session imports its editable values into the
form using `SessionService.create_from_json_file`. Saved runtime artifacts such
as rehearsal instruction counts, save-path counts, latest take turn count, and
timestamps are shown read-only. They are not carried into the next session:
`Start session` always creates a clean draft runtime session from the current
form values.

After the session is started, use the ProducerAgent chat to start rehearsal and
run takes. Actor turns stream into the Dialogue panel, and ProducerAgent tool
status appears in the ProducerAgent chat.

## Experiment Scenarios

The commands below assume the virtual environment is already activated:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Ingest A Corpus

Use this first to create a durable corpus id and vector store.

```powershell
python scripts/ingest_corpus.py `
  --source path\to\book.txt `
  --title "Book Title" `
  --author "Author" `
  --language en `
  --corpus-id book-title `
  --chunk-size 1000 `
  --chunk-overlap 150 `
  --max-chunks 200 `
  --max-chars 200000
```

This creates:

```text
corpora/<corpus_id>/
  corpus_info.json
  source.txt
  chunks.jsonl
  vector_store/
```

By default, ingestion runs a Gutenberg-aware cleaner before chunking. It removes standard Project Gutenberg header/footer boilerplate, normalizes CRLF/CR line endings, and unwraps hard-wrapped prose lines while preserving obvious headings and lists. Add `--no-clean` only if you need to preserve exact source line breaks.

Parameters:

- `--source`: required local `.txt` source path.
- `--title`: required corpus title.
- `--author`: optional author string.
- `--language`: optional language label, default `unknown`.
- `--corpus-id`: optional durable corpus id. If omitted, one is derived.
- `--chunk-size`: chunk size, default `1000`.
- `--chunk-overlap`: chunk overlap, default `150`.
- `--max-chunks`: optional cap on chunks to store.
- `--max-chars`: optional cap on source characters after cleaning.
- `--no-clean`: optional flag to disable source cleaning.

## Experiment Runner

Use `scripts/run_experiment.py` for RAG Lab experiments. One invocation loads one complete input JSON file, calls one approved operation, and writes one output JSON file to `runs/experiments/`.

```powershell
python scripts/run_experiment.py generate_pre_read_query --input experiment_input_templates/generate_pre_read_query_input.json
```

The runner prints the created output path, for example:

```text
runs\experiments\20260515T123012Z_a1b2c3d4_generate_pre_read_query_output.json
```

Approved operations:

- `generate_pre_read_query`
- `retrieve_rehearsal_fragments`
- `generate_post_read_instruction`
- `generate_turn`
- `run_take`

Input templates live in `experiment_input_templates/`. Each template is a full input envelope for one operation:

- `generate_pre_read_query_input.json`
- `retrieve_rehearsal_fragments_input.json`
- `generate_post_read_instruction_input.json`
- `generate_turn_input.json`
- `run_take_input.json`

Edit the relevant template values before running. The template objects use the same raw JSON shape as the Pydantic models in `storylab/rag_lab/models.py`; there are no separate `actor.json`, `scene.json`, or `llm_settings.json` sidecar files.

### Runner Outputs

Every experiment output has this shape:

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

`input` is the fully resolved raw JSON passed to the service. `result` is the raw domain result. `settings` records the loaded settings with secrets removed; `openrouter_api_key` is written as `null`.

### Referencing Previous Runs

Any input field may use a previous experiment output. A plain JSON path uses that output's `result` field:

```json
{
  "query_plan": "runs/experiments/previous_generate_pre_read_query_output.json"
}
```

Use an explicit selector when you need a value from the previous run's resolved input:

```json
{
  "actor": {
    "from_experiment_output": "runs/experiments/previous_generate_pre_read_query_output.json",
    "select": "input.actor"
  },
  "query_plan": {
    "from_experiment_output": "runs/experiments/previous_generate_pre_read_query_output.json",
    "select": "result"
  }
}
```

Supported selectors are `result` and `input.<field_name>`. The runner rejects missing files, unsupported selectors, missing selected fields, and values that do not validate for the operation argument.

### Experiment flow

Run pre-read query generation:

```powershell
python scripts/run_experiment.py generate_pre_read_query --input experiment_input_templates/generate_pre_read_query_input.json
```

Put the printed output path into `retrieve_rehearsal_fragments_input.json`, then run retrieval:

```powershell
python scripts/run_experiment.py retrieve_rehearsal_fragments --input experiment_input_templates/retrieve_rehearsal_fragments_input.json
```

Put the retrieval output path into `generate_post_read_instruction_input.json`, then generate actor rehearsal instructions:

```powershell
python scripts/run_experiment.py generate_post_read_instruction --input experiment_input_templates/generate_post_read_instruction_input.json
```

Use the post-read output to generate one actor turn:

```powershell
python scripts/run_experiment.py generate_turn --input experiment_input_templates/generate_turn_input.json
```

Use two actor instruction outputs to run a disposable take:

```powershell
python scripts/run_experiment.py run_take --input experiment_input_templates/run_take_input.json
```

## Session Runner

Use `scripts/run_session.py` for file-based runtime session operations. The
runner currently starts rehearsal from a saved `CoreSession` JSON file, writes
the updated session JSON, and prints the output path.

Start rehearsal from a draft session:

```powershell
python scripts/run_session.py start_rehearsal_from_draft `
  --input preset/sample_runtime_session.json `
  --output runs/sessions/room-clearout-ready.json
```

Start rehearsal again from an already ready session:

```powershell
python scripts/run_session.py start_rehearsal_from_ready `
  --input runs/sessions/room-clearout-ready.json `
  --output runs/sessions/room-clearout-refreshed.json
```

Omit `--output` to use the default save path under `runs/sessions/`:

```powershell
python scripts/run_session.py start_rehearsal_from_draft --input preset/sample_runtime_session.json
```

Operations:

- `start_rehearsal_from_draft`: loads an input session whose `status` is
  `draft`, runs rehearsal for each actor, and saves the session with `status`
  `ready`.
- `start_rehearsal_from_ready`: loads an input session whose `status` is
  `ready`, regenerates rehearsal instructions, clears any latest take, and saves
  the refreshed `ready` session.

The input file must be a complete `CoreSession` JSON object with `status`,
`scene`, and at least one actor. For ready-session inputs, one rehearsal
instruction per actor is required before the runner can refresh rehearsal.



## Tests

```powershell
pytest -q
ruff check .
pyright
```

## Type Checking In VS Code

The command-line type check uses `pyrightconfig.json`. VS Code Pylance uses the same Pyright engine and is configured in `.vscode/settings.json` to use the local `.venv`, workspace diagnostics, and the same `basic` type-checking mode.
