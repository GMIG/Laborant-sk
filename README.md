# StoryLab RAG Lab

StoryLab RAG Lab is the first reusable vertical slice for source-grounded literary scene experiments. It ingests a local text corpus, stores chunks in a persistent Chroma vector store, retrieves source fragments, generates post-read rehearsal instructions, injects those instructions into an actor prompt, and saves experiment logs.

This is not the full StoryLab app. It does not implement persistent sessions, director orchestration, item inventory, prompt snapshots, or a UI. Current take support is a lightweight disposable runner for RAG Lab experiments.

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

## Run Script Overview

The `run_*.py` scripts are lightweight experiment entrypoints:

- `scripts/run_pre_read.py`: generate a rehearsal pre-read query plan.
- `scripts/run_retrieval.py`: retrieve chunks from one corpus using raw text or one saved pre-read query item.
- `scripts/run_post_read.py`: turn retrieved fragments into actor rehearsal instructions.
- `scripts/run_rehearsal_instruction.py`: run pre-read, per-query retrieval, and post-read in one command.
- `scripts/run_actor_turn.py`: generate one actor turn from rehearsal instructions.
- `scripts/run_take.py`: alternate two actors through a lightweight disposable take.
- `scripts/run_preset_rehearsal_and_take.py`: run multi-actor rehearsal from a preset, then generate a take.
- `scripts/run_rag_lab.py`: compact legacy smoke-test flow for retrieval plus actor turn generation.

### 2. Generate A Rehearsal Pre-Read Query

Use this after choosing an active actor character, the source character that actor is based on, and a scene. It produces a configured-count Director pre-read query plan and can save the full experiment record to `runs/rehearsal_pre_read/`.

```powershell
python scripts/run_pre_read.py `
  --character-name "Olenka" `
  --based-on-character "Olenka" `
  --scene "Olenka is alone in the office after a public disagreement and must decide whether to speak honestly." `
  --actor-id olenka `
  --source-corpus-id chekhov-darling `
  --scene-id office-disagreement `
  --save-log
```

Parameters:

- `--character-name` / `--scene-character-name`: required active actor character name, sent to pre-read as `scene_character_name`.
- `--based-on-character` / `--based-on-character-name`: required source character name used for corpus query planning, sent to pre-read as `based_on_character_name`.
- `--scene`: required scene premise or stage text.
- `--actor-id`: optional actor id, default `actor-experiment`.
- `--source-corpus-id`: optional corpus id label, default `corpus-experiment`. Query planning records it but does not retrieve from it.
- `--scene-id`: optional scene id, default `scene-experiment`.
- `--save-log`: optional flag to save the run to disk.
- `--log-dir`: optional log directory, default `runs/rehearsal_pre_read/`.

### 3. Run Retrieval And Save Results

Use raw text retrieval when you already know the retrieval query. With `--save-log`, retrieval parameters, corpus metadata, retrieved chunk ids, and retrieved chunk previews are saved to disk.

```powershell
python scripts/run_retrieval.py `
  --corpus-id chekhov-darling `
  --query "Olenka attachment dependency pressure emotional need" `
  --top-k 3 `
  --show-info `
  --save-log
```

Use a saved rehearsal pre-read result when you want retrieval to run from one of the generated query-plan items. Query numbers are 1-based.

```powershell
python scripts/run_retrieval.py `
  --corpus-id chekhov-darling `
  --rehearsal-pre-read-log runs\rehearsal_pre_read\20260508T145125Z_30679dea.json `
  --query-number 2 `
  --top-k 3 `
  --show-info `
  --save-log
```

Parameters:

- `--corpus-id`: required corpus id to retrieve from.
- `--query`: raw retrieval query text. Mutually exclusive with `--rehearsal-pre-read-log`.
- `--rehearsal-pre-read-log`: saved `runs/rehearsal_pre_read/*.json` file. Mutually exclusive with `--query`.
- `--query-number`: 1-based query number from the rehearsal pre-read file, default `1`.
- `--top-k`: number of chunks to retrieve, default `3`.
- `--save-log`: optional flag to save retrieval output to disk.
- `--log-dir`: optional log directory, default `runs/rag_lab/`.
- `--show-info`: optional flag to print diagnostics together with retrieved chunks.

### 4. Generate Post-Read Actor Instructions

Use a saved retrieval log to generate post-read actor rehearsal instructions. If the retrieval log came from a pre-read query, character and scene metadata are loaded automatically.

```powershell
python scripts/run_post_read.py `
  --retrieval-log runs\rag_lab\20260508T152506Z_e273f2a5.json `
  --save-log
```

Override or provide missing character and scene metadata:

```powershell
python scripts/run_post_read.py `
  --retrieval-log runs\rag_lab\20260508T152506Z_e273f2a5.json `
  --character-name "Olenka" `
  --based-on-character "Olenka" `
  --scene "Two people must clear out someone else's room by evening." `
  --actor-id olenka `
  --scene-id room-clearing `
  --save-log
```

Use inline retrieved chunks JSON for quick manual experiments:

```powershell
python scripts/run_post_read.py `
  --character-name "Olenka" `
  --based-on-character "Olenka" `
  --scene "Two people must clear out someone else's room by evening." `
  --source-corpus-id chekhov-darling `
  --retrieved-chunks-json '[{"corpus_id":"chekhov-darling","chunk_id":"chunk_00001","text":"Olenka speaks with restraint.","metadata":{"corpus_id":"chekhov-darling"}}]' `
  --save-log
```

Parameters:

- `--retrieval-log`: saved retrieval JSON file. Mutually exclusive with `--retrieved-chunks-json`.
- `--retrieved-chunks-json`: inline JSON list of retrieved chunk objects. Mutually exclusive with `--retrieval-log`.
- `--character-name` / `--scene-character-name`: actor character name; required for inline mode and for retrieval logs without pre-read metadata.
- `--based-on-character` / `--based-on-character-name`: source character name; required for inline mode and for retrieval logs without pre-read metadata.
- `--scene`: scene premise or stage text; required for inline mode and for retrieval logs without pre-read metadata.
- `--source-corpus-id`: source corpus id; required for inline mode.
- `--actor-id`: optional actor id, default `actor-experiment` or pre-read metadata when available.
- `--query-id`: optional query id, default pre-read metadata when available.
- `--scene-id`: optional scene id, default `scene-experiment` or pre-read metadata when available.
- `--query-used`: optional query text for inline chunk mode, default scene text.
- `--save-log`: optional flag to save the run to disk.
- `--log-dir`: optional log directory, default `runs/rehearsal_post_read/`.

### 5. Generate Actor Instructions From A Scene And Source Corpus

Use this when you want one CLI experiment to run the whole instruction path: pre-read query planning, per-query retrieval, and post-read actor instruction generation. Each generated `RehearsalQueryItem` is retrieved independently; the script selects the first unique chunk per query item and sends those selected fragments to post-read. The post-read prompt receives `character_name`, `new_scene_premise`, and `retrieved_fragments`; source ids stay outside the LLM prompt and are preserved in structured outputs.

```powershell
python scripts/run_rehearsal_instruction.py `
  --character-name "Olenka" `
  --based-on-character "Olenka" `
  --new-scene-premise "Olenka is alone in the office after a public disagreement and must decide whether to speak honestly." `
  --source-corpus-id chekhov-darling `
  --actor-id olenka `
  --scene-id office-disagreement `
  --top-k 3 `
  --save-log
```

By default, stdout contains only the generated instruction object. Add `--show-info` to print the full nested stage payload. With `--save-log`, the full experiment payload is saved to `runs/rehearsal_instruction/`.

Preset mode uses the same JSON shape as `preset/sample_rehearsal_and_take.json`. It runs rehearsal for each actor and emits one `rehearsal_post_read` payload per actor:

```powershell
python scripts/run_rehearsal_instruction.py `
  --preset preset\sample_rehearsal_and_take.json `
  --save-log
```

Without `--save-log`, stdout is an aggregate `preset_rehearsal_post_read` object containing each actor id and post-read payload. With `--save-log`, one actor-specific file is written to `runs/rehearsal_post_read/`, and each result includes its `log_path`. Add `--show-info` to include each actor's pre-read and retrieval payloads in stdout.

Parameters:

- `--character-name` / `--scene-character-name`: required active actor character name, sent to pre-read as `scene_character_name`.
- `--based-on-character` / `--based-on-character-name`: required source character name used for corpus query planning, sent to pre-read as `based_on_character_name`.
- `--new-scene-premise`: required scene premise or stage text. `--scene` is also accepted.
- `--source-corpus-id`: required actor source corpus id to retrieve from. `--source-id` is also accepted.
- `--actor-id`: optional actor id, default `actor-experiment`.
- `--scene-id`: optional scene id, default `scene-experiment`.
- `--top-k`: optional chunks to retrieve per query item. If omitted, uses `settings.json` field `rehearsal.retrieval_top_k`, default `3`.
- `--preset`: optional preset JSON path for multi-actor post-read generation. Mutually exclusive with single-actor inputs.
- `--show-info`: optional flag to print the nested pre-read, retrieval, and post-read payload.
- `--save-log`: optional flag to save the run to disk.
- `--log-dir`: optional log directory, default `runs/rehearsal_instruction/` in single-actor mode and `runs/rehearsal_post_read/` in preset mode.

### 6. Generate One Actor Turn

Use this after post-read has produced `ActorRehearsalInstruction`. The actor prompt receives the active `character_name`, the actor rehearsal instructions, and empty `scene_state` / `recent_dialogue` fields for now. The model must return:

```text
ACTION: ...
LINE: ...
```

Use a full rehearsal-instruction log:

```powershell
python scripts/run_actor_turn.py `
  --rehearsal-instruction-log runs\rehearsal_instruction\20260511T140000Z_abcdef12.json `
  --save-log
```

Use a direct post-read log:

```powershell
python scripts/run_actor_turn.py `
  --post-read-log runs\rehearsal_post_read\20260511T140000Z_abcdef12.json `
  --save-log
```

For older post-read logs that do not include `based_on_character`, pass it explicitly:

```powershell
python scripts/run_actor_turn.py `
  --post-read-log runs\rehearsal_post_read\20260511T140000Z_abcdef12.json `
  --based-on-character "Olenka" `
  --save-log
```

Use inline instructions for quick manual experiments:

```powershell
python scripts/run_actor_turn.py `
  --character-name "Olenka" `
  --based-on-character "Olenka" `
  --source-corpus-id chekhov-darling `
  --actor-instructions "1. Lived past: carry old dependence as pressure. 2. Objective: keep control. 3. Obstacle: shame blocks direct speech. 4. Actions: deflect, test. 5. Do not play: do not explain the source." `
  --save-log
```

By default, stdout contains only the generated actor turn. Add `--show-info` to print prompt metadata and input provenance. With `--save-log`, the full payload is saved to `runs/actor_turn/`.

Parameters:

- `--rehearsal-instruction-log` / `--post-read-log`: saved instruction-producing JSON log. Mutually exclusive with `--actor-instructions`.
- `--actor-instructions`: inline rehearsal instruction text. Mutually exclusive with log input.
- `--character-name` / `--scene-character-name`: active actor character name; required for inline mode and can override log metadata.
- `--based-on-character` / `--based-on-character-name`: source character name; required for inline mode and for older post-read logs without this metadata.
- `--source-corpus-id`: source corpus id; required for inline mode and can override log metadata.
- `--actor-id`: optional actor id, default `actor-experiment` or log metadata when available.
- `--instruction-id`: optional inline instruction id, default `instruction-inline`.
- `--supporting-sources-json`: optional inline JSON list of source references.
- `--model-name`: optional actor model override for this actor.
- `--temperature`: optional actor temperature override.
- `--show-info`: optional flag to print the full actor-turn payload.
- `--save-log`: optional flag to save the run to disk.
- `--log-dir`: optional log directory, default `runs/actor_turn/`.

### 7. Run A Lightweight Take From Two Post-Read Logs

Use this after generating two `rehearsal_post_read` files for the same `scene_id`. The runner alternates actors, sends each turn the accumulated recent dialogue, and returns a disposable `TakeResult`.

```powershell
python scripts/run_take.py `
  runs\rehearsal_post_read\act1.json `
  runs\rehearsal_post_read\act2.json `
  --max-turns 10 `
  --save-log
```

Parameters:

- `POST_READ_LOG`: exactly two saved `rehearsal_post_read` JSON files.
- `--scene`: optional scene text override. If omitted, the scene text is loaded from the post-read logs.
- `--max-turns`: maximum actor turns to generate, default `4`.
- `--save-log`: optional flag to save the take payload to disk.
- `--log-dir`: optional log directory, default `runs/take/`.

### 8. Run Preset Rehearsal And Take

Use this when a preset owns the actors, scene, retrieval count, and take length. The sample preset lives at `preset/sample_rehearsal_and_take.json`.

```powershell
python scripts/run_preset_rehearsal_and_take.py `
  preset\sample_rehearsal_and_take.json `
  --save-log
```

The preset contains `preset_id`, `top_k`, `max_turns`, one `scene`, and an `actors` list. Each actor entry includes `actor_id`, `scene_character_name`, `based_on_character_name`, and `source_corpus_id`.

By default, stdout contains `run_type`, `preset_id`, and `take_result`. Add `--show-info` to print the full nested rehearsal and take payload. With `--save-log`, the full payload is saved to `runs/preset_rehearsal_and_take/`.

Parameters:

- `preset`: required path to the preset JSON file.
- `--show-info`: optional flag to print full pre-read, retrieval, post-read, and take details.
- `--save-log`: optional flag to save the full payload to disk.
- `--log-dir`: optional log directory, default `runs/preset_rehearsal_and_take/`.

### 9. Run The Compact RAG Lab Flow

`run_rag_lab.py` is a compact smoke-test flow. It retrieves chunks from one corpus, wraps the provided `--director-instruction` as an `ActorRehearsalInstruction`, generates one `ActorTurn`, and saves a log to `runs/rag_lab/`.

```powershell
python scripts/run_rag_lab.py `
  --corpus-id book-title `
  --actor-name Anna `
  --cue "fear of emotional exposure" `
  --target-actor-name Vronsky `
  --pressure-type fear `
  --scene-setup "Anna and Vronsky meet in a private room after a public slight." `
  --director-instruction "Let Anna answer with restrained tension."
```

Parameters:

- `--corpus-id`: required corpus id to retrieve from.
- `--actor-name`: required active actor character name.
- `--cue`: required retrieval cue.
- `--target-actor-name`: optional target/partner name included in retrieval query.
- `--pressure-type`: optional pressure label included in retrieval query.
- `--top-k`: number of chunks to retrieve, default `3`.
- `--scene-setup`: required scene setup text, kept for legacy CLI compatibility.
- `--director-instruction`: required actor instruction text used for the generated turn.
- `--recent-dialogue`: optional legacy field, currently not sent by `ActorService`.

## Tests

```powershell
pytest -q
ruff check .
pyright
```

## Type Checking In VS Code

The command-line type check uses `pyrightconfig.json`. VS Code Pylance uses the same Pyright engine and is configured in `.vscode/settings.json` to use the local `.venv`, workspace diagnostics, and the same `basic` type-checking mode.
