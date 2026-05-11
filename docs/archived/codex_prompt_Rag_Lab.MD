# Codex Prompt: Build StoryLab RAG Lab from Zero

You are working in the StoryLab repository.

Your task is to create the first implementation milestone: **RAG Lab**.

This is not the full StoryLab application yet. It is a small, reusable vertical slice that proves the core RAG idea before building Session, Take, Director, Actor orchestration, item tools, and the full Streamlit UI.

## Project background

StoryLab is intended to become a source-grounded rehearsal workbench for literary scene generation.

Future full app concept:

- user selects a public-domain literary corpus
- user creates a session with two actors and a director
- director plans a take
- actors generate N lines without director interference
- actors may recall memory from the corpus
- actors may take or put simple items
- director evaluates the completed take
- user accepts, restarts, or stops
- only accepted takes update actor session memory

Current milestone:

```text
Build the RAG Lab first.
```

The RAG Lab must answer this question:

```text
Can public-domain corpus memory be ingested, retrieved, transformed into a grounded memory response, injected into an actor prompt, and evaluated?
```

## Scope of this milestone

Build only what is necessary for this pipeline:

```text
Corpus ingestion
  ↓
Retrieval
  ↓
RAG memory response generation
  ↓
RAG response evaluation
  ↓
Actor prompt injection
  ↓
Actor output generation
  ↓
Actor output evaluation
  ↓
Experiment logging
```

Do not build the full app yet.

Do not implement full Session / Take / Director lifecycle yet.

Do not implement item inventory yet.

Do not implement prompt snapshots yet.

Do not implement multi-agent orchestration yet.

The code should still be designed so the useful pieces can later be integrated into the full app.


## Empty repository bootstrap

Assume this prompt may be run from an almost empty repository that contains only:

```text
AGENTS.md or AGENTS.MD
.env
```

Before implementing the RAG Lab, set up a small, conventional Python project environment.

### Python virtual environment

Create a local virtual environment named `.venv` if it does not already exist.

Recommended commands for Unix/macOS/Git Bash:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Recommended activation command for Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

Do not commit `.venv`.

### requirements.txt

Create a `requirements.txt` suitable for the RAG Lab. Keep it simple. Do not introduce Poetry, Pipenv, Hatch, or a large packaging setup unless the repository already uses one.

A reasonable first dependency set is:

```text
python-dotenv
pydantic>=2
langchain
langchain-community
langchain-openai
langchain-chroma
chromadb
ragas
datasets
pandas
tqdm
pytest
```

Notes:

- Use `langchain-openai` for OpenAI-compatible chat model access through OpenRouter.
- Use `langchain-chroma` and `chromadb` for the first persistent vector store unless the repo already has a different vector DB choice.
- Use `ragas` for optional RAG evaluation; the lab must degrade gracefully if RAGAS is unavailable or not configured.
- Keep dependency versions unpinned initially unless version conflicts appear. If a conflict appears, pin only what is necessary and document why.

After creating `requirements.txt`, install dependencies into the active virtual environment:

```bash
python -m pip install -r requirements.txt
```

### Environment variables

Use the existing `.env` file if present. Never overwrite it.

If `.env.example` does not exist, create one with placeholder values only:

```text
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
STORYLAB_CHAT_MODEL=
STORYLAB_EMBEDDING_MODEL=
```

The code should load environment variables with `python-dotenv`, but secrets must not be committed.

### Git setup

If the folder is not already a Git repository, initialize it:

```bash
git init
```

Create a `.gitignore` appropriate for this project. Include at least:

```text
.venv/
.env
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
.DS_Store
corpora/*/vector_store/
runs/rag_lab/*.json
runs/rag_lab/*.jsonl
```

Keep these placeholder files tracked where useful:

```text
corpora/.gitkeep
runs/rag_lab/.gitkeep
```

Do not automatically commit unless explicitly asked. At the end of the setup, run `git status` and report what changed.

### Minimal project hygiene

Create a short `README.md` if none exists. It should explain:

```text
what RAG Lab is
how to create/activate the venv
how to install requirements
which environment variables are needed
how to ingest a corpus
how to run a retrieval test
how to run the full RAG Lab flow
```

Keep the first version small and executable. Prefer scripts and tests over broad application scaffolding.


## Existing architecture direction

### Future component overview

This RAG Lab should become the lower-left core of the future architecture.

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit UI"]

    subgraph App["StoryLab Application"]
        UI --> SessionService["SessionService\ncreate / load / save sessions"]
        UI --> CorpusService["CorpusService\ncreate / load corpora"]
        UI --> TakeManager["TakeManager\nstart / run / accept / restart takes"]

        TakeManager --> SessionService
        TakeManager --> DirectorService["DirectorService\nplan take / evaluate take"]
        TakeManager --> ActorService["ActorService\ngenerate actor turns"]
        TakeManager --> ToolRegistry["ToolRegistry\nvalidate and execute tools"]
        TakeManager --> EvaluationService["EvaluationService\nRAGAS / LLM judge / human feedback"]

        ToolRegistry --> MemoryRecallTool["recall_memory tool"]
        ToolRegistry --> UseItemTool["use_item tool\ntake / put"]
        ToolRegistry --> ControlTakeTool["control_take tool\nrestart / stop"]

        ControlTakeTool --> TakeManager
        MemoryRecallTool --> CorpusService
        UseItemTool --> ItemService["ItemService\nitem state / inventory"]
    end

    subgraph LangChain["LangChain Layer"]
        LCModels["Chat models\nOpenRouter-compatible"]
        LCTools["LangChain tools"]
        LCRetrievers["Retrievers"]
        LCMessages["SystemMessage / HumanMessage / AIMessage / ToolMessage"]
    end

    subgraph Storage["Persistence"]
        SQLite["SQLite DB\nsessions / takes / prompts / tool calls / feedback"]
        VectorDB["Vector DBs\none per corpus or namespace"]
        CorpusFiles["Corpus files\nsource text / chunks / corpus_info.json"]
    end

    subgraph External["External Services"]
        OpenRouter["OpenRouter\nLLM API"]
        Embeddings["Embedding model"]
        RAGAS["RAGAS evaluation"]
    end

    CorpusService --> LCRetrievers
    CorpusService --> CorpusFiles
    CorpusService --> VectorDB
    CorpusService --> Embeddings

    SessionService --> SQLite
    TakeManager --> SQLite
    ItemService --> SQLite
    EvaluationService --> SQLite

    DirectorService --> LCModels
    ActorService --> LCModels
    EvaluationService --> LCModels

    DirectorService --> LCMessages
    ActorService --> LCMessages
    ToolRegistry --> LCTools

    LCModels --> OpenRouter
    LCRetrievers --> VectorDB
    EvaluationService --> RAGAS
```

For this milestone, implement only these parts:

```text
CorpusService
CorpusRegistry
CorpusIndex
MemoryRecallTool or equivalent memory recall function
RAG response generator
RAG evaluator
Actor prompt runner
Actor output evaluator
experiment logging
```

### Simplified corpus operations class model

Use this as the implementation target for RAG Lab.

```mermaid
classDiagram
    class CorpusService {
        +create_corpus(upload) CorpusInfo
        +load_corpus(corpus_id) CorpusIndex
        +list_corpora() List~CorpusInfo~
        +validate_corpus(corpus_id) ValidationResult
        +retrieve(corpus_id, query, top_k, filters) List~RetrievedChunk~
    }

    class CorpusRegistry {
        +save_info(corpus_info) void
        +load_info(corpus_id) CorpusInfo
        +list_infos() List~CorpusInfo~
        +exists(corpus_id) bool
    }

    class CorpusInfo {
        +corpus_id
        +title
        +author
        +language
        +source_path
        +vector_store_path
        +embedding_model
        +splitter_config
        +chunk_count
        +created_at
        +status
    }

    class CorpusIndex {
        +corpus_id
        +vector_store
        +retriever
        +retrieve(query, top_k, filters) List~RetrievedChunk~
    }

    class MemoryRecallTool {
        +recall_memory(request) MemoryRecallResult
    }

    class RetrievedChunk {
        +chunk_id
        +text
        +score
        +metadata
    }

    class MemoryRecallResult {
        +memory_type
        +query_used
        +fragments
        +source_chunk_ids
        +derived_note
    }

    class ValidationResult {
        +success
        +errors
    }

    CorpusService --> CorpusRegistry
    CorpusService --> CorpusInfo
    CorpusService --> CorpusIndex
    CorpusService --> ValidationResult
    CorpusIndex --> RetrievedChunk
    MemoryRecallTool --> CorpusService
    MemoryRecallTool --> MemoryRecallResult
```

## Required deliverables

Create a minimal but clean RAG Lab implementation with the following features.

### 1. Corpus ingestion

Implement a corpus creation flow:

```text
text file path or uploaded text
  → validate
  → load with LangChain or direct text loader
  → split into chunks
  → embed chunks
  → persist vector store
  → write corpus_info.json
  → optionally write chunks.jsonl
  → register corpus
```

The corpus should be encoded once and reused.

Store each corpus separately, preferably like this:

```text
corpora/
  <corpus_id>/
    corpus_info.json
    source.txt
    chunks.jsonl
    vector_store/
```

If the chosen vector database strongly prefers one DB with namespaces or collections, that is acceptable, but keep corpus separation explicit in metadata.

### 2. Corpus registry

Implement a registry that can:

```text
list corpora
load corpus_info
check if corpus exists
save corpus_info
```

The registry can be file-based JSON for now. Do not introduce a full SQLite schema just for RAG Lab unless already convenient.

### 3. Query ingestion and retrieval

Implement a retrieval function that accepts:

```text
corpus_id
query
top_k
optional filters
```

It should return structured retrieved chunks:

```text
chunk_id
text
score if available
metadata
```

The output must be inspectable.

Add a simple script or command to run retrieval from the terminal.

### 4. Memory recall request

Implement a structured memory recall request. Do not let actor logic later generate arbitrary raw vector queries.

Suggested model:

```text
MemoryRecallRequest
  actor_name
  memory_type
  cue
  target_actor_name optional
  pressure_type optional
  top_k
```

Allowed memory types for now:

```text
voice
relationship
event
object
place
behavior_under_pressure
```

The code should convert the structured request into a stable retrieval query.

Example:

```json
{
  "actor_name": "Anna",
  "memory_type": "behavior_under_pressure",
  "cue": "fear of emotional exposure",
  "target_actor_name": "Vronsky",
  "pressure_type": "fear",
  "top_k": 3
}
```

Possible generated retrieval query:

```text
Anna Vronsky fear emotional exposure shame pressure indirect speech
```

### 5. Generate RAG memory response

Given retrieved fragments, generate a memory response.

The response is not actor dialogue yet.

It should be a source-grounded memory note, for example:

```json
{
  "memory_type": "behavior_under_pressure",
  "query_used": "Anna Vronsky fear emotional exposure shame pressure indirect speech",
  "source_chunk_ids": ["chunk_12", "chunk_44"],
  "derived_note": "When under emotional pressure, Anna tends to speak indirectly at first, then becomes sharper when she feels exposed.",
  "limits": "This is an interpretation grounded in retrieved fragments, not a direct corpus fact."
}
```

Keep source fragments and generated note separate.

### 6. Evaluate RAG response

Implement two evaluation layers.

#### Manual/simple evaluator

At minimum, save enough data to manually inspect:

```text
query
retrieved chunks
memory response
source ids
```

Optionally include a manual relevance field:

```text
0 = irrelevant
1 = partially relevant
2 = relevant
```

#### RAGAS evaluator

Add RAGAS integration if dependencies and API access are available.

Use RAGAS only for narrow RAG evaluation:

```text
faithfulness
response relevancy
context precision or context relevance
context recall only if reference answer exists
```

If RAGAS is not installed or not configured, implement a graceful fallback that stores a clear message rather than crashing the whole lab.

Do not use RAGAS to judge dramatic quality.

### 7. Inject memory response into actor prompt

Implement an actor prompt experiment.

Input:

```text
actor_name
scene_setup
director_instruction
recent_dialogue optional
memory_recall_result
retrieved fragments
```

The actor prompt must clearly label:

```text
source fragments
memory note
scene setup
director instruction
output rules
```

Actor output rules:

```text
write only this actor's next turn
do not write the other actor
do not summarize the source
do not explain the corpus
do not quote long passages from the source
use recalled memory as pressure, not as text to copy
```

Generate one actor response.

### 8. Evaluate actor response

Implement an LLM judge or structured evaluator for actor output.

Evaluation dimensions:

```text
source_grounding
instruction_following
uses_memory_without_copying
writes_only_active_actor
does_not_overexplain
genericness_risk
overall_comment
```

Return structured JSON where possible.

If LLM judge is unavailable, save the prompt/output pair for manual review.

### 9. Experiment logging

Every RAG Lab run should be saved as JSON or JSONL.

Store:

```text
timestamp
corpus_id
memory recall request
query used
retrieved chunk ids
retrieved chunk previews
memory response
actor prompt input
actor output
RAG evaluation result if available
actor evaluation result if available
model names
configuration
```

Recommended path:

```text
runs/rag_lab/<timestamp>_<short_id>.json
```

## Suggested minimal file structure

Use the existing repository structure if present. If starting from zero, use this lightweight structure:

```text
README.md
requirements.txt
.env.example
.gitignore
storylab/
  __init__.py
  rag_lab/
    __init__.py
    models.py
    config.py
    corpus_service.py
    corpus_registry.py
    memory_recall.py
    rag_response.py
    actor_prompt.py
    evaluation.py
    run_logger.py
scripts/
  ingest_corpus.py
  run_retrieval.py
  run_rag_lab.py
corpora/
  .gitkeep
runs/
  rag_lab/
    .gitkeep
tests/
  test_corpus_registry.py
  test_memory_recall.py
```

Do not build the full StoryLab service tree yet.

## LangChain usage guidance

Use LangChain for:

```text
document loading
text splitting
embeddings
vector store persistence
retriever access
chat model calls
message objects where useful
```

Use the installed LangChain package variants in the repo. If the repo already uses specific packages, follow them.

Prefer clear adapter functions so package changes are localized.

Do not create a large abstraction layer over LangChain unless needed.

## LLM provider guidance

The project is expected to use OpenRouter through an OpenAI-compatible API where possible.

Use environment variables.

Do not hard-code API keys.

Suggested environment variables:

```text
OPENROUTER_API_KEY
OPENROUTER_BASE_URL
STORYLAB_CHAT_MODEL
STORYLAB_EMBEDDING_MODEL
```

If an embedding provider is not configured, allow a local embedding model if already available in the environment. If neither is available, fail with a clear error.

## Testing plan

Implement small tests where practical.

Minimum checks:

```text
corpus_info can be written and loaded
corpus registry lists created corpora
retrieval result contains chunk ids and metadata
memory recall request builds a stable query
memory recall result preserves source chunk ids
actor prompt contains labelled source fragments and memory note
experiment log is written successfully
```

Do not overfit tests to exact LLM text.

For LLM outputs, test schema and presence of fields rather than exact phrasing.

## RAG Lab acceptance criteria

The milestone is complete when this works end-to-end:

```text
1. Ingest a small public-domain text file.
2. Persist its vector store and corpus_info.json.
3. Run a memory recall request.
4. Retrieve relevant source chunks.
5. Generate a source-grounded memory note.
6. Evaluate or log the RAG response.
7. Inject memory note and fragments into an actor prompt.
8. Generate one actor turn.
9. Evaluate or log the actor turn.
10. Save a complete experiment log.
```

## Important non-goals

Do not implement these in the RAG Lab milestone:

```text
full SessionService
full TakeManager
DirectorService
ItemService
control_take UI
prompt snapshots
actor inventories
multi-agent orchestration
accept/restart take lifecycle
cross-session memory
Streamlit production UI
```

A tiny optional Streamlit or CLI lab UI is acceptable only if it helps inspect RAG behavior quickly.

## Design constraints for future integration

The RAG Lab code should later plug into the full app as follows:

```text
CorpusService -> full CorpusService
CorpusRegistry -> full corpus registry
MemoryRecallRequest/Result -> recall_memory tool schema
Actor prompt runner -> ActorService prompt experiment base
RAG evaluator -> EvaluationService RAGAS module
run logs -> future evaluation records
```

Keep source corpus and generated dialogue strictly separate.

Do not store generated actor dialogue in the corpus vector store.

## First implementation order

Work in this order:

```text
1. Inspect repository and existing files.
2. Initialize Git if needed and create `.gitignore`.
3. Create `.venv` instructions, `requirements.txt`, and `.env.example`; do not overwrite `.env`.
4. Install dependencies into the active virtual environment if execution is allowed.
5. Create minimal models and config.
6. Implement CorpusRegistry.
7. Implement CorpusService.create_corpus and load_corpus.
8. Implement retrieval.
9. Implement MemoryRecallRequest and query builder.
10. Implement memory response generation.
11. Implement RAG evaluation fallback and optional RAGAS integration.
12. Implement actor prompt runner.
13. Implement actor output evaluator.
14. Implement experiment logging.
15. Add scripts to run ingestion, retrieval, and full RAG Lab flow.
16. Add minimal tests.
17. Update README usage notes.
18. Run tests or runnable smoke checks.
19. Run `git status` and report changed files.
```

## Style expectations

Write simple, readable Python.

Prefer typed dataclasses or Pydantic models.

Avoid hidden global state.

Avoid large framework abstractions.

Make intermediate artifacts inspectable.

Make errors explicit and helpful.

Keep the first version boring and working.
