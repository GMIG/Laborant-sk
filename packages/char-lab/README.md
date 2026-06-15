# char-lab Package

Character Lab owns corpus, rehearsal, take, session, ProducerAgent, Streamlit,
and session-viewer behavior.

This package depends on `lab_core` for shared LLM provider dispatch, generic LLM
settings, and invocation logging.

# Character Lab

Character Lab is a source-grounded rehearsal room for testing the dramatic abilities of large language models.

The project asks a practical question: can an LLM play a literary character in a new dramatic situation without becoming generic, flat, or merely imitative? Instead of asking a model to simply "act like Sherlock Holmes", Character Lab builds character behaviour from evidence found in a local text corpus. The system retrieves relevant fragments from a literary source, transforms them into playable character instructions, and uses those instructions to generate an improvised dialogue between two LLM-powered characters.

The project is built around a simple improv premise: a situation is decided in advance, the characters are prepared through source-grounded rehearsal, and then a short take is generated. A take is not treated as a final answer. It is closer to a rehearsal attempt: something that can be inspected, judged, restarted, or improved.

Character Lab works best with public-domain literary texts, for example Arthur Conan Doyle's *A Study in Scarlet*. A user selects a corpus and defines which fictional character should be reconstructed from it. The system then performs a **Read Rehearsal**: it searches the corpus for evidence about the character's behaviour, relationships, habits, conflicts, social pressure, and likely actions. From these retrieved fragments, it creates compact acting instructions such as objectives, obstacles, tactics, subtext, and behavioural tendencies.

After the rehearsal phase, two characters enter the same scene. Each character may be powered by a different LLM model, which makes the system useful not only as a creative tool, but also as a small evaluation lab for comparing how different models handle dialogue, character consistency, source grounding, and improvisational pressure.

A user controls the process through a tool-enabled chatbot. The user can ask ProducerAgent to start rehearsal, run or retry a take with a director instruction, and save the active session. The goal is not to simulate real human psychology, but to build a practical system for dramaturgical text generation: source evidence becomes character pressure, character pressure becomes dialogue, and dialogue can be evaluated as a rehearsal result.

In short, Character Lab is a compact RAG and tool-calling application for literary improvisation and LLM evaluation. It combines local corpus retrieval, character instruction generation, multi-model dialogue, and user-directed scene control in a Streamlit interface.

> [!WARNING]
> This repository is under active development. The CLI, UI, and JSON schemas may change, and the repository includes experimental data that is not intended for production use.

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
OLLAMA_BASE_URL=
```

Non-secret model, prompt, path, embedding, and rehearsal defaults live in
`settings.json`. Edit that file to choose default models, prompt files, corpus
paths, run output paths, embedding settings, and rehearsal limits:

```json
{
  "paths": {
    "corpora_dir": "corpora",
    "runs_dir": "runs"
  },
  "provider": {
    "openrouter_base_url": "https://openrouter.ai/api/v1",
    "ollama_base_url": "http://localhost:11434"
  },
  "embeddings": {
    "model": "text-embedding-3-small",
    "fallback_model": "deterministic-hash-v1"
  },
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
      "provider": "openrouter",
      "model": "provider/model-name",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    },
    "producer_agent": {
      "model": "provider/model-name",
      "temperature": 0,
      "max_tokens": 800,
      "prompt_path": "prompts/producer_agent_prompt.md",
      "reasoning": null
    }
  },
  "rehearsal": {
    "pre_read_query_count": 3,
    "retrieval_top_k": 3
  },
  "async_limits": {
    "max_concurrent_actor_rehearsals": 2,
    "max_concurrent_retrievals": 3,
    "max_concurrent_ingestions": 1
  }
}
```

Text generation steps require the relevant model settings and fail fast when they are missing. Corpus ingestion and retrieval still support deterministic local embeddings for smoke tests and offline development.

Actor turns can use a local Ollama model by setting an actor or the default
`llm.actor_turn` settings to `"provider": "ollama"` and choosing an Ollama
model name, for example `"llama3.1"`. Ollama must already be running, and the
model must already be pulled with `ollama pull <model>`. If `provider` is
omitted in older saved sessions, actor turns continue to use OpenRouter.

## Package Layout

The core runtime package lives at `packages/char-lab/src/char_lab/`.

- `packages/char-lab/src/char_lab/models.py` contains the shared Pydantic contracts.
- `packages/char-lab/src/char_lab/config.py`, `packages/char-lab/src/char_lab/runtime_logging.py`, and `packages/char-lab/src/char_lab/async_limits.py` contain shared settings and runtime helpers.
- `packages/char-lab/src/char_lab/corpus/` owns corpus ingestion, cleaning, registry metadata, embeddings, vector-store access, and retrieval.
- `packages/char-lab/src/char_lab/llm/` owns model/client construction helpers.
- `packages/char-lab/src/char_lab/services/` owns rehearsal, actor turn generation, take sequencing, session lifecycle, and ProducerAgent orchestration.
- `packages/char-lab/src/char_lab_streamlit/` is the separate Streamlit UI package.
- `scripts/` contains thin CLI entrypoints.

Core modules must not import `char_lab_streamlit`; UI code and scripts import the core package.

## Char Lab Streamlit UI

![Screenshot](Screenshot.png "Streamlit UI Screenshot")

Run the local Streamlit UI from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run packages\char-lab\src\char_lab_streamlit\app.py
```

To enable concise local runtime logs for configuration, model calls, tools,
retrieval, rehearsal, and takes, pass `--log-level INFO` as a Streamlit script
argument:

```powershell
.\.venv\Scripts\streamlit.exe run packages\char-lab\src\char_lab_streamlit\app.py -- --log-level INFO
```

Routine lifecycle logging defaults to `WARNING`; logs do not include prompts,
generated dialogue, retrieved source text, director instructions, or API keys.

Streamlit prints a local URL, usually:

```text
http://localhost:8501
```

Run the local session viewer separately:

```powershell
.\.venv\Scripts\streamlit.exe run packages\char-lab\src\char_lab_session_viewer\app.py
```

The UI starts with settings unlocked and no active runtime session. Edit the
left-panel settings, then click `Start session`. Starting a session creates or
resumes a `CoreSession`, creates a new `ProducerAgent`, locks settings, and
clears any previous ProducerAgent chat or live dialogue.

The top control exposes max turns. The left panel exposes the editable session
configuration:

- session id, rehearsal retrieval top-k, and pre-read evidence category count
- two actor configs: actor id, character name, based-on character, corpus id, model, temperature, max tokens, prompt path, and reasoning JSON
- scene fields: scene id, description, stage description, surroundings, premise, initial conversation item, and constraints JSON
- optional director config

While settings are unlocked, the saved-session dropdown loads JSON files from
`runs/sessions/`. Selecting a saved session imports its editable values into the
form using `SessionService.create_from_json_file`. Saved runtime artifacts such
as rehearsal result counts, save-path counts, latest take turn count, and
timestamps are shown read-only. If no saved session is loaded, `Start session`
creates a fresh draft runtime session from the current form values. If a saved
session is loaded, `Start session` resumes that saved session with the editable
form values applied, preserving existing runtime artifacts.

After the session is started, use the ProducerAgent chat to start rehearsal and
run takes. Actor turns stream into the Dialogue panel, and ProducerAgent tool
status appears in the ProducerAgent chat. The optional director config is stored
on the session, but current take generation uses the explicit director
instruction passed to `run_take`.

## ProducerAgent CLI

For a terminal-based ProducerAgent loop, run:

```powershell
python scripts/run_producer_agent.py --session examples/sessions/sample_runtime_session.json --phase draft
```

All operational scripts accept the same startup logging option:

```powershell
python scripts/run_producer_agent.py --session examples/sessions/sample_runtime_session.json --phase draft --log-level INFO
python scripts/run_experiment.py generate_turn --input examples/experiment_input_templates/generate_turn_input.json --log-level INFO
python scripts/run_session.py start_rehearsal_from_draft --input examples/sessions/sample_runtime_session.json --log-level INFO
python scripts/ingest_corpus.py --source path\to\book.txt --title "Book Title" --log-level INFO
```

The CLI loads a `CoreSession` seed file, starts a ProducerAgent, and accepts
natural-language commands until you enter `exit` or `quit`. Use `--phase` to
match the seed session status: `draft`, `ready`, or `take_completed`.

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

Runtime LLM and corpus workflows use asynchronous service APIs. Rehearsal can
overlap independent actors and retrieval queries while take dialogue remains
sequential. Corpora remain embedded local Chroma stores; index creation and
similarity search execute in bounded worker threads rather than requiring a
Chroma server.

## Experiment Runner

Use `scripts/run_experiment.py` for Char Lab experiments. One invocation loads one complete input JSON file, calls one approved operation, and writes one output JSON file to `runs/experiments/`.

```powershell
python scripts/run_experiment.py generate_pre_read_query --input examples/experiment_input_templates/generate_pre_read_query_input.json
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

Input templates live in `examples/experiment_input_templates/`. Each template is a full input envelope for one operation:

- `generate_pre_read_query_input.json`
- `retrieve_rehearsal_fragments_input.json`
- `generate_post_read_instruction_input.json`
- `generate_turn_input.json`
- `run_take_input.json`

Named example inputs live in `examples/experiment_inputs/`. Generated experiment outputs remain under `runs/experiments/` and are local runtime artifacts.

Edit the relevant template values before running. The template objects use the same raw JSON shape as the Pydantic models in `packages/char-lab/src/char_lab/models.py`; there are no separate `actor.json`, `scene.json`, or `llm_settings.json` sidecar files.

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
python scripts/run_experiment.py generate_pre_read_query --input examples/experiment_input_templates/generate_pre_read_query_input.json
```

Put the printed output path into `retrieve_rehearsal_fragments_input.json`, then run retrieval:

```powershell
python scripts/run_experiment.py retrieve_rehearsal_fragments --input examples/experiment_input_templates/retrieve_rehearsal_fragments_input.json
```

Put the retrieval output path into `generate_post_read_instruction_input.json`, then generate actor rehearsal instructions:

```powershell
python scripts/run_experiment.py generate_post_read_instruction --input examples/experiment_input_templates/generate_post_read_instruction_input.json
```

Use the post-read output to generate one actor turn:

```powershell
python scripts/run_experiment.py generate_turn --input examples/experiment_input_templates/generate_turn_input.json
```

Use two actor instruction outputs to run a disposable take:

```powershell
python scripts/run_experiment.py run_take --input examples/experiment_input_templates/run_take_input.json
```

## Session Runner

Use `scripts/run_session.py` for file-based runtime session operations. The
runner currently starts rehearsal from a saved `CoreSession` JSON file, writes
the updated session JSON, and prints the output path.

Start rehearsal from a draft session:

```powershell
python scripts/run_session.py start_rehearsal_from_draft `
  --input examples/sessions/sample_runtime_session.json `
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
python scripts/run_session.py start_rehearsal_from_draft --input examples/sessions/sample_runtime_session.json
```

Operations:

- `start_rehearsal_from_draft`: loads an input session whose `status` is
  `draft`, runs rehearsal for each actor, and saves the session with `status`
  `ready`.
- `start_rehearsal_from_ready`: loads an input session whose `status` is
  `ready`, regenerates rehearsal results, clears any latest take, and saves
  the refreshed `ready` session.

The input file must be a complete `CoreSession` JSON object with `status`,
`scene`, and at least one actor. For ready-session inputs, one rehearsal result
per actor is required before the runner can refresh rehearsal. Legacy saved
sessions containing only final rehearsal instructions are migrated when loaded.



## Tests

```powershell
ruff format .
pytest -q
ruff check .
pyright
```

## Type Checking In VS Code

The command-line type check uses `pyrightconfig.json`. VS Code Pylance uses the same Pyright engine and is configured in `.vscode/settings.json` to use the local `.venv`, workspace diagnostics, and the same `basic` type-checking mode.
