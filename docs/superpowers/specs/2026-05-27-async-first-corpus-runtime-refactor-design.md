# Async-First Corpus And Runtime Refactor Design

## Status

Approved design direction for implementation planning.

- Branch: `async-first-corpus-runtime-refactor`
- Baseline commit: `6be66e6` (`Persist rehearsal result provenance`)
- API compatibility: breaking changes are acceptable
- Vector store decision: retain embedded local Chroma with bounded
  executor-offloaded access

## Summary

Convert Character Lab's corpus and runtime workflows to async-first contracts.
The conversion includes corpus ingestion, vector retrieval, rehearsal LLM
calls, actor turns, take orchestration, session orchestration, ProducerAgent,
and first-party runners.

Use concurrency only where it preserves domain behavior:

- rehearse independent actors concurrently;
- execute independent retrieval queries for one actor concurrently;
- retain deterministic retrieval merging in query-plan order;
- keep take turns sequential because each turn consumes prior dialogue;
- serialize commands sent to one mutable `ProducerAgent` instance.

Retain local embedded Chroma storage under corpus directories. Chroma index
creation and similarity searches remain synchronous library operations executed
behind bounded `asyncio.to_thread(...)` calls. This keeps the current local
deployment model while making the application event-loop friendly.

## Goals

- Make expensive corpus and runtime workflows expose async-only application
  contracts.
- Use LangChain async chat invocation for every generative model call.
- Improve rehearsal latency through bounded actor and retrieval concurrency.
- Preserve actor/corpus provenance and atomic rehearsal-result replacement.
- Preserve ordered, context-dependent dialogue generation during takes.
- Keep the Streamlit UI responsive and compatible with runtime event delivery.
- Establish explicit concurrency controls rather than relying on unrestricted
  task creation.

## Non-Goals

- No migration from embedded Chroma to Chroma server mode.
- No native-async claim for embedded Chroma vector operations.
- No parallel generation of dialogue turns within one take.
- No concurrent user commands against one active session agent.
- No new actor tools, inventory, ownership, or item-location behavior.
- No broad context manager or lifecycle abstraction.
- No requirement to convert small prompt, settings, metadata, or log JSON file
  reads and writes to asynchronous file APIs.
- No preservation of synchronous service API compatibility.

## Existing System Analysis

### Model And Retrieval Calls

The current runtime performs slow calls synchronously:

| Workflow | Current module | Current operation |
| --- | --- | --- |
| Rehearsal pre-read query | `storylab/rag_lab/rehearsal.py` | `ChatOpenAI.invoke(...)` |
| Rehearsal post-read instruction | `storylab/rag_lab/rehearsal.py` | `ChatOpenAI.invoke(...)` |
| Actor dialogue turn | `storylab/rag_lab/actor_service.py` | actor chat model `.invoke(...)` |
| ProducerAgent decision/tool loop | `storylab/rag_lab/producer_agent.py` | agent app `.invoke(...)` |
| Corpus indexing | `storylab/rag_lab/corpus_service.py` | `Chroma.from_documents(...)` |
| Corpus retrieval | `storylab/rag_lab/corpus_service.py` | `similarity_search_with_score(...)` |

### Bottlenecks

`SessionService.start_rehearsal()` currently runs complete actor pipelines one
after another. For each actor, `RehearsalService.retrieve_rehearsal_fragments()`
also searches query items one after another. Both levels contain independent
work that can overlap without changing source ownership.

`TakeManager.run_take()` is intentionally different. Each actor turn receives
the accumulated `recent_dialogue`; parallel actor turns would remove or alter
that input and change take behavior.

`ProducerAgent` owns mutable session, chat history, event, and sink state.
Parallel invocations of the same agent instance would race even if the service
methods underneath it are async.

The Streamlit app already executes ProducerAgent work in a background thread
and relays tool/turn events through a queue. Async conversion does not itself
replace that user-visible event boundary.

### Chroma Constraint

The project uses `langchain_chroma.Chroma(persist_directory=...)`, an embedded
local vector-store integration. In the installed LangChain stack,
`asimilarity_search_with_score(...)` for this integration is inherited from
LangChain Core and calls synchronous similarity search through an executor.

The installed `chromadb` package also exposes `AsyncHttpClient`, but that client
connects to a Chroma HTTP server. Adopting it would change the deployment and
storage-access model and is outside this design.

## Considered Strategies

### Strategy A: Async Core With Sync Compatibility Wrappers

Introduce async implementations while keeping synchronous service wrappers for
existing callers.

Advantages:

- Lowest immediate migration risk.
- Allows scripts and UI to migrate incrementally.

Disadvantages:

- Leaves two service APIs to maintain.
- Makes it easier for new code to continue using blocking paths.
- Does not match the accepted freedom to break application APIs.

### Strategy B: Async-First, Actor-Level Concurrency Only

Convert first-party workflows to async and run actor rehearsal pipelines
concurrently, but continue retrieval queries sequentially within each actor.

Advantages:

- Meaningful speedup with simpler local Chroma behavior.
- Smaller concurrency testing surface.

Disadvantages:

- Leaves independent query retrieval latency on the critical path.
- Underuses the async conversion when evidence-category count increases.

### Strategy C: Async-First With Actor And Retrieval Concurrency

Convert corpus and runtime workflows to async-only contracts, overlap actor
rehearsal pipelines, and overlap independent retrieval queries within each
actor. Keep embedded Chroma behind bounded executor offloading.

Advantages:

- Best latency opportunity without changing take semantics or infrastructure.
- Establishes an async architecture for future independent sessions.
- Preserves current local corpus deployment.

Disadvantages:

- Requires explicit resource limits and concurrency tests.
- Worker-thread Chroma operations cannot be cancelled promptly once started.
- Embedding requests invoked inside embedded Chroma are event-loop safe through
  offloading, but are not directly awaited native-async embedding calls.

### Selected Strategy

Strategy C is selected.

## Async Contract Inventory

### Async-Only Workflow Methods

The following operations become async application APIs. Existing synchronous
service contracts are not retained.

| Module | Async operation | Reason |
| --- | --- | --- |
| `storylab/rag_lab/corpus_service.py` | `CorpusIndex.retrieve(...)` | Await bounded embedded-Chroma search |
| `storylab/rag_lab/corpus_service.py` | `CorpusService.create_corpus(...)` | Await expensive embedding/index construction |
| `storylab/rag_lab/corpus_service.py` | `CorpusService.retrieve(...)` | Await vector retrieval path |
| `storylab/rag_lab/rehearsal.py` | `generate_pre_read_query(...)` | Await pre-read LLM |
| `storylab/rag_lab/rehearsal.py` | `retrieve_rehearsal_fragments(...)` | Await concurrent corpus searches |
| `storylab/rag_lab/rehearsal.py` | `generate_post_read_instruction(...)` | Await post-read LLM |
| `storylab/rag_lab/rehearsal.py` | `run_read_rehearsal(...)` | Compose async rehearsal stages |
| `storylab/rag_lab/actor_service.py` | `generate_turn(...)` | Await actor chat model |
| `storylab/rag_lab/take_manager.py` | `run_take(...)` | Await sequential actor turns |
| `storylab/rag_lab/session_service.py` | `start_rehearsal(...)` | Await concurrent actor pipelines |
| `storylab/rag_lab/session_service.py` | `run_take(...)` | Await take manager |
| `storylab/rag_lab/producer_agent.py` | `ainvoke(...)` | Await LangChain agent execution |
| `scripts/run_experiment.py` | experiment execution path | Execute async registered operations |
| `scripts/run_session.py` | rehearsal execution path | Await async session service |
| `scripts/run_producer_agent.py` | command loop invocation | Await ProducerAgent |
| `scripts/ingest_corpus.py` | ingestion execution path | Await corpus indexing |

### Operations That May Remain Synchronous Internally

Small bounded local operations remain synchronous unless implementation evidence
shows they materially block UI or concurrent tasks:

- settings load and merge helpers;
- reading static prompt Markdown content;
- `CorpusRegistry` metadata JSON operations;
- session JSON load/save and legacy-payload migration;
- experiment output logging;
- prompt formatting, parsing, validation, and Pydantic model construction.

These functions may be called before or after awaited workflow work. They must
not grow into large corpus-content or vector-index operations.

## Concurrency Architecture

### Runtime Limits

Add explicit concurrency settings with conservative initial defaults:

| Setting | Default | Purpose |
| --- | ---: | --- |
| `async_limits.max_concurrent_actor_rehearsals` | `2` | Bound full actor rehearsal pipelines |
| `async_limits.max_concurrent_llm_calls` | `2` | Bound simultaneous remote/local chat calls |
| `async_limits.max_concurrent_retrievals` | `3` | Bound Chroma search workers and embedded query embedding work |
| `async_limits.max_concurrent_ingestions` | `1` | Prevent concurrent embedded index creation by default |

Limits are configuration, not domain data. They belong in application settings,
not `CoreSession`, `ActorRehearsalResult`, or saved experiment input envelopes.

### Limit Holder

Introduce a narrow runtime helper that owns only semaphores constructed from
settings. It must not load state, assemble prompts, call models, retrieve data,
or mutate sessions.

Conceptual interface:

```python
class AsyncLimits:
    actor_rehearsals: asyncio.Semaphore
    llm_calls: asyncio.Semaphore
    retrievals: asyncio.Semaphore
    ingestions: asyncio.Semaphore
```

Services sharing one runtime workflow should receive the same limit holder so
limits are applied coherently rather than once per service instance.
In the current application, that means one composed service graph used by one
active session or runner. A later multi-session host may inject one shared
limit holder across session graphs when process-wide provider throttling is
required; that hosting change is not required for this refactor.

### Per-Actor Rehearsal

`SessionService` remains the owner of session lifecycle and result commits. It
adds a private async operation for one actor:

```python
async def _rehearse_actor(...) -> ActorRehearsalResult:
    query = await rehearsal_service.generate_pre_read_query(...)
    chunks = await rehearsal_service.retrieve_rehearsal_fragments(...)
    instruction = await rehearsal_service.generate_post_read_instruction(...)
    return ActorRehearsalResult(...)
```

`start_rehearsal(...)` runs these operations concurrently, bounded by the
actor-rehearsal semaphore. Result storage remains in `session.actors` order,
not completion order.

### Per-Actor Retrieval

After a pre-read query is generated, each query item independently searches
only that actor's selected corpus. `retrieve_rehearsal_fragments(...)` starts
bounded retrieval tasks for all query items, then merges candidate lists in
the original `query_plan.items` order.

The existing deduplication semantics remain:

1. inspect each query item's candidate list in query-plan order;
2. select the first chunk not previously selected;
3. preserve actor and corpus ids in each selected chunk/reference.

Completion timing must never determine saved fragment ordering.

### Takes

`TakeManager.run_take(...)` becomes async but does not use turn concurrency:

```python
for turn_index in range(max_turns):
    turn = await actor_service.generate_turn(
        ...,
        recent_dialogue=recent_dialogue,
    )
    recent_dialogue.append(entry)
```

This preserves the current contract that each actor reacts to every earlier
generated turn in the take.

### ProducerAgent Serialization

`ProducerAgent.ainvoke(...)` uses the LangChain async agent interface and owns
an invocation lock. One instance services one command at a time because its
session, chat history, runtime sink, and tool-event list are mutable.

Internal concurrency in `start_rehearsal` is allowed after the tool has been
selected. Concurrent commands that attempt to mutate one active session are
not allowed.

## Embedded Chroma Design

### Retained Storage Model

Each corpus continues to be encoded once and stored under its corpus directory
using embedded local Chroma. No Chroma server, new storage protocol, or corpus
metadata migration is introduced.

### Worker Ownership

Chroma construction, blocking work, and cleanup must execute within the same
synchronous worker function. Do not create a local store on the event-loop
thread, operate on it in a worker, and release it elsewhere.

Conceptual retrieval shape:

```python
def _retrieve_sync(...) -> list[RetrievedChunk]:
    store = self._vector_store()
    try:
        docs_and_scores = store.similarity_search_with_score(...)
        return _convert_chunks(docs_and_scores)
    finally:
        release_chroma_store(store)

async def retrieve(...) -> list[RetrievedChunk]:
    async with limits.retrievals:
        return await asyncio.to_thread(self._retrieve_sync, ...)
```

Conceptual index construction shape:

```python
def _build_index_sync(...) -> None:
    store = Chroma.from_documents(...)
    try:
        persist_if_supported(store)
    finally:
        release_chroma_store(store)

async def create_corpus(...) -> CorpusInfo:
    ...
    async with limits.ingestions:
        await asyncio.to_thread(self._build_index_sync, ...)
    ...
```

### Embedding Behavior

`OpenAIEmbeddings` can still be supplied to embedded LangChain Chroma. When
Chroma invokes the embedding function during an offloaded synchronous
operation, any remote embedding request occurs inside the worker operation.
It does not block the event loop, but it is not a direct native
`await embeddings.aembed_*()` code path.

This trade-off is accepted in order to retain embedded Chroma and the existing
LangChain vector-store integration.

`max_concurrent_llm_calls` bounds direct chat-model calls. Remote embeddings
triggered internally by offloaded Chroma work are instead bounded indirectly
by `max_concurrent_retrievals` and `max_concurrent_ingestions`; they are not
double-counted as direct chat calls.

### Ingestion Safety

Corpus ingestion retains current all-or-cleanup behavior:

- validate the source and corpus identifier before committing metadata;
- prohibit conflicting corpus ids as today;
- create the corpus/index under the ingestion bound;
- remove a newly created incomplete corpus directory on failure;
- write `CorpusInfo` only after successful index construction.

Index creation is not cancelled mid-write merely because an awaiting caller is
cancelled; the application must allow the worker operation to finish or fail
and apply cleanup accordingly.

## LangChain Use

LangChain remains the preferred integration layer for:

- `ChatOpenAI` and `ChatOllama` async generation through `.ainvoke(...)`;
- `SystemMessage` and `HumanMessage` prompt separation;
- ProducerAgent tool definitions and async agent execution;
- embeddings and embedded Chroma integration;
- existing text-splitting behavior.

StoryLab remains responsible for:

- `CoreSession`, `ActorRehearsalResult`, `TakeResult`, and provenance models;
- which operations may run concurrently;
- session atomicity and lifecycle;
- sequential take semantics;
- concurrency limits;
- logging and persistence boundaries.

## Data Flows

### Corpus Ingestion

```text
CLI/UI request
  -> await CorpusService.create_corpus(...)
  -> validate and prepare source/chunks
  -> acquire ingestion semaphore
  -> worker thread: construct embedded Chroma index and persist
  -> save CorpusInfo metadata
  -> return ready CorpusInfo
```

### Session Rehearsal

```text
await SessionService.start_rehearsal(session)
  -> validate effective rehearsal controls
  -> schedule bounded per-actor pipelines
       -> await pre-read LLM
       -> await bounded concurrent embedded-Chroma retrievals
       -> merge chunks deterministically
       -> await post-read LLM
       -> construct ActorRehearsalResult
  -> after every actor succeeds, replace session.rehearsal_results
  -> clear prior take state and set session ready
```

### Take Generation

```text
await SessionService.run_take(session, instruction)
  -> resolve rehearsal results by actor/corpus
  -> await TakeManager.run_take(...)
       -> await actor turn 1
       -> append dialogue
       -> await actor turn 2 with turn 1 context
       -> ...
  -> save latest in-memory take result and mark completed
```

### ProducerAgent Command

```text
await ProducerAgent.ainvoke(user_input)
  -> acquire agent invocation lock
  -> await LangChain agent/tool selection
  -> async tool may await rehearsal or take workflow
  -> emit existing runtime events
  -> update control-only chat history
  -> release lock
```

## Error Handling And Cancellation

### Rehearsal Atomicity

Concurrent rehearsal must not mutate `session.rehearsal_results`,
`latest_take_result`, `latest_director_instruction`, or session status until
all actor pipelines complete successfully.

If one actor fails:

- propagate or report the error through the current caller boundary;
- cancel pending sibling coroutine work where possible;
- do not store partial new rehearsal results;
- accept that already-running Chroma worker calls may finish in the
  background.

### Corpus Failure

A failed new ingestion removes only its newly created incomplete corpus
directory, matching current behavior. It must never remove an existing
successfully registered corpus.

### Agent Failure

Agent tool errors continue to produce error events/results without putting
actor dialogue or retrieved source content in ProducerAgent history. The
invocation lock must be released in `finally` logic.

### Cancellation Limitation

Native async LLM calls can participate in coroutine cancellation according to
provider support. Executor-offloaded embedded Chroma work cannot be assumed to
stop when its awaiting coroutine is cancelled. The report and future UI must
describe cancellation as best-effort for vector operations.

## Entry Points And UI

### Command-Line Runners

Synchronous process entry points remain normal Python `main()` functions, but
they start async application work with `asyncio.run(...)`.

- `scripts/ingest_corpus.py` awaits corpus creation.
- `scripts/run_session.py` awaits rehearsal execution.
- `scripts/run_experiment.py` uses an async operation registry and awaits
  selected operations.
- `scripts/run_producer_agent.py` runs an async command loop that awaits agent
  invocations.

These are launch adapters, not preserved synchronous domain APIs.

### Streamlit

Streamlit currently uses a worker thread and queue to make tool and actor-turn
events visible during a rerun-based UI lifecycle. Preserve this event contract
for the first async migration.

The worker invokes the async agent workflow through an event-loop bridge, for
example `asyncio.run(agent.ainvoke(...))`. Replacing the queue/rendering model,
adding token streaming, or adding cancellation controls requires separate UI
behavior design.

## Affected Modules

| Module | Primary change |
| --- | --- |
| `storylab/rag_lab/config.py` | Parse concurrency-limit settings |
| `storylab/rag_lab/embeddings.py` | Continue embedding construction; document worker-executed use through Chroma |
| `storylab/rag_lab/corpus_service.py` | Async ingestion/retrieval plus bounded worker functions |
| `storylab/rag_lab/rehearsal.py` | Async LLM calls and ordered concurrent retrieval |
| `storylab/rag_lab/actor_service.py` | Async actor invocation |
| `storylab/rag_lab/take_manager.py` | Async sequential dispatcher |
| `storylab/rag_lab/session_service.py` | Concurrent actor rehearsal and async take call |
| `storylab/rag_lab/producer_agent.py` | Async agent/tools and invocation lock |
| `scripts/ingest_corpus.py` | Async entry bridge |
| `scripts/run_experiment.py` | Async explicit operation registry |
| `scripts/run_session.py` | Async entry bridge |
| `scripts/run_producer_agent.py` | Async agent loop |
| `char_lab_streamlit/app.py` | Async agent worker bridge while retaining event queue |
| `tests/*` | Async fakes, concurrency, failure, and ordering assertions |

## Testing Strategy

### Unit And Integration Coverage

Add or update tests for:

- `CorpusService.create_corpus(...)` awaits offloaded index creation and
  retains cleanup behavior on failure;
- corpus retrieval is awaitable and obeys retrieval concurrency bounds;
- multiple retrieval queries overlap but merge in query-plan order with the
  existing deduplication behavior;
- pre-read, post-read, and actor turns use async chat invocations;
- per-actor rehearsal pipelines overlap while stored results follow actor-list
  order;
- an actor rehearsal failure leaves prior session results and take state
  unchanged;
- `TakeManager` awaits each turn sequentially and supplies accumulated
  dialogue context;
- `ProducerAgent` uses async tools, emits current runtime events, and
  serializes invocations for one agent instance;
- experiment registry operations remain explicit while being awaitable;
- CLI entry bridges invoke async workflows correctly;
- Streamlit's worker bridge continues to deliver started, turn, completed, and
  result events in valid order.

### Concurrency Test Method

Use controllable async fakes with `asyncio.Event` barriers and active-operation
counters. Avoid wall-clock-only assertions. Tests should prove overlap,
configured maximum concurrency, ordering after completion-order variation, and
atomic failure behavior.

### Normal Verification

After implementation, activate the existing virtual environment and run:

```powershell
pytest -q
ruff check .
pyright
```

Async tests may require adding and configuring `pytest-asyncio` unless the
chosen pytest version and test style use a different established coroutine
runner.

## Implementation Sequencing

The later implementation plan should stage the conversion so each step has
focused tests:

1. Add async-limit configuration and a minimal shared semaphore holder.
2. Convert embedded corpus ingestion/retrieval boundaries and corpus tests.
3. Convert rehearsal LLM/retrieval paths and deterministic concurrent merge.
4. Convert actor generation and sequential take orchestration.
5. Convert session rehearsal orchestration with atomic concurrent actors.
6. Convert ProducerAgent/tools with serialized invocation.
7. Convert runners and Streamlit worker bridge.
8. Run full verification and update user-facing documentation.

This is implementation sequencing, not permission to implement before review
of this design report and creation of an implementation plan.

## References

- LangChain agents: <https://docs.langchain.com/oss/python/langchain/agents>
- LangChain ChatOpenAI integration:
  <https://docs.langchain.com/oss/python/integrations/chat/openai>
- LangChain Chroma integration:
  <https://docs.langchain.com/oss/python/integrations/vectorstores/chroma>
- Chroma clients: <https://docs.trychroma.com/reference/python/client>
- Chroma client-server mode:
  <https://docs.trychroma.com/docs/run-chroma/client-server>
