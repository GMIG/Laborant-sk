# Async-First Corpus And Runtime Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task inline in one session. Do not dispatch concurrent implementation agents. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert corpus and runtime workflows to async-first APIs, overlapping independent rehearsal work while retaining embedded Chroma storage and sequential dialogue turns.

**Architecture:** Use LangChain `.ainvoke(...)` for generated text calls and `asyncio.to_thread(...)` behind small semaphores for embedded Chroma operations. Construct a shared `AsyncLimits` object inside each top-level async workflow so actor and retrieval tasks in that workflow share bounds without persisting event-loop-bound semaphores across Streamlit worker runs. Keep StoryLab responsible for session atomicity, corpus provenance, and take ordering.

**Tech Stack:** Python 3, `asyncio`, Pydantic v2, LangChain chat/model wrappers, `langchain-chroma` embedded storage, Streamlit, pytest, ruff, pyright.

---

## Execution Constraint

Implementation of this plan is intentionally single-agent and inline. The
runtime feature itself still includes concurrent actor rehearsal, concurrent
retrieval calls, and a lock protecting one mutable `ProducerAgent` instance.
Those are application behaviors, not instructions to run implementation tasks
in parallel.

## Scope Notes

- Follow the approved design in
  `docs/superpowers/specs/2026-05-27-async-first-corpus-runtime-refactor-design.md`.
- Synchronous application workflow compatibility is not retained.
- Do not add `pytest-asyncio`; tests use `asyncio.run(...)` so dependency
  changes are unnecessary.
- Keep small prompt, metadata, settings, run-log, and session JSON file
  operations synchronous.
- Do not add cancellation endpoints, retries, streaming tokens, provider rate
  limit middleware, or Chroma server mode.
- Do not modify the existing untracked files under `runs/sessions/` or
  `storylab/rag_lab/Untitled-1.md`.

## File Structure

- Create `storylab/rag_lab/async_limits.py`
  - Hold the four semaphore instances needed within one active async workflow.
  - Build semaphores from validated `Settings` values.

- Modify `storylab/rag_lab/config.py`
  - Add four positive integer concurrency settings and parse the
    `async_limits` JSON section.

- Modify `settings.json`
  - Expose conservative async-limit defaults.

- Modify `storylab/rag_lab/corpus_service.py`
  - Make ingestion and retrieval APIs async.
  - Keep embedded Chroma construction/search/release inside worker-thread
    synchronous helpers.

- Modify `storylab/rag_lab/rehearsal.py`
  - Await pre-read and post-read chat calls.
  - Run independent retrieval queries concurrently and merge in query-plan
    order.

- Modify `storylab/rag_lab/actor_service.py`
  - Await actor chat calls.

- Modify `storylab/rag_lab/take_manager.py`
  - Await actor service while retaining the sequential turn loop.

- Modify `storylab/rag_lab/session_service.py`
  - Await takes and execute actor rehearsal pipelines concurrently.
  - Retain atomic replacement of persisted rehearsal results.

- Modify `storylab/rag_lab/producer_agent.py`
  - Expose `ainvoke(...)`, async tools, and one-instance invocation locking.

- Modify `scripts/ingest_corpus.py`, `scripts/run_experiment.py`,
  `scripts/run_session.py`, and `scripts/run_producer_agent.py`
  - Adapt first-party CLI workflows to async service contracts using
    `asyncio.run(...)` only at process boundaries.

- Modify `char_lab_streamlit/app.py`
  - Run `ProducerAgent.ainvoke(...)` in the existing background worker/queue
    boundary.

- Modify focused tests under `tests/`
  - Use `asyncio.run(...)` for async workflows.
  - Add small deterministic concurrency assertions for the new overlapping
    paths.

- Modify `README.md`
  - Document async runtime execution and embedded-Chroma offloading.

### Task 1: Add Workflow Concurrency Settings And Semaphore Holder

**Files:**
- Create: `storylab/rag_lab/async_limits.py`
- Modify: `storylab/rag_lab/config.py`
- Modify: `settings.json`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Add settings tests for async limit defaults and JSON values**

Add assertions to `test_load_settings_uses_safe_defaults_without_settings_json`
in `tests/test_config.py`:

```python
    assert settings.max_concurrent_actor_rehearsals == 2
    assert settings.max_concurrent_llm_calls == 2
    assert settings.max_concurrent_retrievals == 3
    assert settings.max_concurrent_ingestions == 1
```

Extend the JSON payload in `test_load_settings_reads_json_defaults_and_env_key`
with:

```python
                "async_limits": {
                    "max_concurrent_actor_rehearsals": 4,
                    "max_concurrent_llm_calls": 5,
                    "max_concurrent_retrievals": 6,
                    "max_concurrent_ingestions": 2,
                },
```

and add:

```python
    assert settings.max_concurrent_actor_rehearsals == 4
    assert settings.max_concurrent_llm_calls == 5
    assert settings.max_concurrent_retrievals == 6
    assert settings.max_concurrent_ingestions == 2
```

Add rejection coverage:

```python
def test_load_settings_rejects_zero_async_limit(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps({"async_limits": {"max_concurrent_retrievals": 0}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(project_root=tmp_path)
```

- [ ] **Step 2: Run settings tests to verify the new fields are missing**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_config.py -q
```

Expected: FAIL on missing `Settings.max_concurrent_*` attributes or the zero
limit not being validated.

- [ ] **Step 3: Add validated settings and parse the JSON section**

In `storylab/rag_lab/config.py`, add fields after the rehearsal controls:

```python
    max_concurrent_actor_rehearsals: int = Field(default=2, ge=1)
    max_concurrent_llm_calls: int = Field(default=2, ge=1)
    max_concurrent_retrievals: int = Field(default=3, ge=1)
    max_concurrent_ingestions: int = Field(default=1, ge=1)
```

In `load_settings(...)`, load the new section:

```python
    async_limits = _section(payload, "async_limits")
```

and pass these fields into `Settings(...)`:

```python
        max_concurrent_actor_rehearsals=async_limits.get(
            "max_concurrent_actor_rehearsals",
            defaults.max_concurrent_actor_rehearsals,
        ),
        max_concurrent_llm_calls=async_limits.get(
            "max_concurrent_llm_calls",
            defaults.max_concurrent_llm_calls,
        ),
        max_concurrent_retrievals=async_limits.get(
            "max_concurrent_retrievals",
            defaults.max_concurrent_retrievals,
        ),
        max_concurrent_ingestions=async_limits.get(
            "max_concurrent_ingestions",
            defaults.max_concurrent_ingestions,
        ),
```

Add the section to `settings.json`:

```json
  "async_limits": {
    "max_concurrent_actor_rehearsals": 2,
    "max_concurrent_llm_calls": 2,
    "max_concurrent_retrievals": 3,
    "max_concurrent_ingestions": 1
  }
```

- [ ] **Step 4: Add the small workflow-local semaphore holder**

Create `storylab/rag_lab/async_limits.py`:

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from storylab.rag_lab.config import Settings


@dataclass(frozen=True)
class AsyncLimits:
    actor_rehearsals: asyncio.Semaphore
    llm_calls: asyncio.Semaphore
    retrievals: asyncio.Semaphore
    ingestions: asyncio.Semaphore

    @classmethod
    def from_settings(cls, settings: Settings) -> AsyncLimits:
        return cls(
            actor_rehearsals=asyncio.Semaphore(
                settings.max_concurrent_actor_rehearsals
            ),
            llm_calls=asyncio.Semaphore(settings.max_concurrent_llm_calls),
            retrievals=asyncio.Semaphore(settings.max_concurrent_retrievals),
            ingestions=asyncio.Semaphore(settings.max_concurrent_ingestions),
        )
```

Do not instantiate `AsyncLimits` in long-lived service constructors. A later
task constructs one inside each top-level async workflow so semaphores belong
to the active event loop.

- [ ] **Step 5: Run settings tests and lint the new helper**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_config.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/config.py storylab/rag_lab/async_limits.py tests/test_config.py
```

Expected: PASS.

- [ ] **Step 6: Commit the settings foundation**

```powershell
git add settings.json storylab/rag_lab/config.py storylab/rag_lab/async_limits.py tests/test_config.py
git commit -m "Add async workflow concurrency settings"
```

### Task 2: Convert Embedded Corpus Ingestion And Retrieval To Async Boundaries

**Files:**
- Modify: `storylab/rag_lab/corpus_service.py`
- Modify: `scripts/ingest_corpus.py`
- Modify: `tests/test_corpus_service.py`

- [ ] **Step 1: Convert corpus tests to await the public workflow API**

In `tests/test_corpus_service.py`, import `asyncio` and add:

```python
def _run(coro):
    return asyncio.run(coro)
```

Change each use of corpus creation and retrieval:

```python
    info = _run(
        service.create_corpus(
            source_path=source,
            title="Tiny Test",
            corpus_id="tiny-test",
            chunk_size=80,
            chunk_overlap=10,
        )
    )
    chunks = _run(
        service.retrieve(info.corpus_id, "Anna emotional exposure voice", top_k=2)
    )
```

Apply the same `_run(service.create_corpus(...))` form in the character-limit
and failed-ingestion tests.

Add a focused offload/API test with a fake index:

```python
def test_retrieve_awaits_async_corpus_index(tmp_path, monkeypatch):
    settings = Settings(project_root=tmp_path, corpora_dir=tmp_path / "corpora")
    service = CorpusService(settings=settings)
    chunk = RetrievedChunk(corpus_id="tiny", chunk_id="chunk_1", text="text")

    class FakeIndex:
        async def retrieve(self, query, top_k=3, filters=None, limits=None):
            assert query == "pressure"
            return [chunk]

    monkeypatch.setattr(service, "load_corpus", lambda corpus_id: FakeIndex())

    assert _run(service.retrieve("tiny", "pressure")) == [chunk]
```

Import `RetrievedChunk` for this test.

Add one configured-bound test for `CorpusIndex.retrieve(...)` using a worker
stub; import `threading`, `CorpusInfo`, `CorpusIndex`, and `AsyncLimits`:

```python
def test_corpus_index_retrieval_obeys_shared_limit(tmp_path, monkeypatch):
    settings = Settings(
        project_root=tmp_path,
        max_concurrent_retrievals=1,
    )
    info = CorpusInfo(
        corpus_id="tiny",
        title="Tiny",
        source_path=str(tmp_path / "source.txt"),
        vector_store_path=str(tmp_path / "vector_store"),
        embedding_model="deterministic-hash-v1",
        splitter_config={},
        chunk_count=1,
        created_at="2026-05-27T00:00:00+00:00",
    )
    index = CorpusIndex(info, settings)
    lock = threading.Lock()
    first_entered = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0

    def fake_retrieve(query, top_k=3, filters=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            first_entered.set()
        release.wait()
        with lock:
            active -= 1
        return []

    monkeypatch.setattr(index, "_retrieve_sync", fake_retrieve)

    async def scenario():
        limits = AsyncLimits.from_settings(settings)
        first = asyncio.create_task(index.retrieve("one", limits=limits))
        await asyncio.to_thread(first_entered.wait)
        second = asyncio.create_task(index.retrieve("two", limits=limits))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(first, second)

    asyncio.run(scenario())
    assert peak == 1
```

- [ ] **Step 2: Run corpus tests to verify synchronous methods cannot be awaited**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_corpus_service.py -q
```

Expected: FAIL because `create_corpus(...)` and `retrieve(...)` currently
return non-awaitable results.

- [ ] **Step 3: Keep Chroma work synchronous internally and offload it**

In `storylab/rag_lab/corpus_service.py`, import `asyncio` and `AsyncLimits`:

```python
import asyncio

from storylab.rag_lab.async_limits import AsyncLimits
```

Move the existing `CorpusIndex.retrieve(...)` body that creates, queries, and
releases the Chroma store into:

```python
    def _retrieve_sync(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Retrieval query must not be empty.")

        store = self._vector_store()
        kwargs: dict[str, Any] = {"k": top_k}
        if filters:
            kwargs["filter"] = filters
        try:
            docs_and_scores = store.similarity_search_with_score(query, **kwargs)
        finally:
            release_chroma_store(store)

        return [
            RetrievedChunk(
                corpus_id=str(
                    document.metadata.get("corpus_id", self.corpus_id)
                ),
                chunk_id=str(document.metadata.get("chunk_id", "unknown")),
                text=document.page_content,
                score=float(score) if score is not None else None,
                metadata=dict(document.metadata),
            )
            for document, score in docs_and_scores
        ]
```

Expose the async wrapper:

```python
    async def retrieve(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        active_limits = limits or AsyncLimits.from_settings(self.settings)
        async with active_limits.retrievals:
            return await asyncio.to_thread(
                self._retrieve_sync,
                query,
                top_k,
                filters,
            )
```

- [ ] **Step 4: Offload only embedded index construction inside ingestion**

Extract the current `Chroma.from_documents(...)` through release block into a
private `CorpusService` method:

```python
    def _create_vector_store_sync(
        self,
        documents: list[Document],
        chunk_ids: list[str],
        vector_store_path: Path,
    ) -> None:
        from langchain_chroma import Chroma

        store = Chroma.from_documents(
            documents=documents,
            embedding=get_embedding_function(self.settings),
            ids=chunk_ids,
            persist_directory=str(vector_store_path),
        )
        try:
            persist = getattr(store, "persist", None)
            if callable(persist):
                persist()
        finally:
            release_chroma_store(store)
```

Change the `create_corpus` declaration from `def create_corpus(` to
`async def create_corpus(`. Add this keyword-only parameter immediately after
the existing `clean_source` parameter:

```python
        *,
        limits: AsyncLimits | None = None,
```

Add the active limit construction as the first statement of the method:

```python
        active_limits = limits or AsyncLimits.from_settings(self.settings)
```

Replace only the existing `from langchain_chroma import Chroma` through
`release_chroma_store(store)` index-construction block with:

```python
            async with active_limits.ingestions:
                await asyncio.to_thread(
                    self._create_vector_store_sync,
                    documents,
                    chunk_ids,
                    vector_store_path,
                )
```

Keep every other existing statement in `create_corpus`: source reading,
cleaning, chunks JSONL writes, registry metadata writes, and cleanup logic. Do
not broaden this task into async file I/O.

Change `CorpusService.retrieve(...)`:

```python
    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        return await self.load_corpus(corpus_id).retrieve(
            query=query,
            top_k=top_k,
            filters=filters,
            limits=limits,
        )
```

- [ ] **Step 5: Update the ingestion CLI process boundary**

In `scripts/ingest_corpus.py`, import `asyncio`, extract the body to an async
function, and leave the process boundary synchronous:

```python
async def _run_ingest(args: argparse.Namespace) -> None:
    service = CorpusService()
    info = await service.create_corpus(
        source_path=args.source,
        title=args.title,
        author=args.author,
        language=args.language,
        corpus_id=args.corpus_id,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        max_chars=args.max_chars,
        clean_source=not args.no_clean,
    )
    print(json.dumps(info.model_dump(mode="json"), indent=2))


def main() -> None:
    asyncio.run(_run_ingest(parse_args()))
```

- [ ] **Step 6: Run corpus verification and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_corpus_service.py tests/test_corpus_registry.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/corpus_service.py scripts/ingest_corpus.py tests/test_corpus_service.py
```

Expected: PASS.

Commit:

```powershell
git add storylab/rag_lab/corpus_service.py scripts/ingest_corpus.py tests/test_corpus_service.py
git commit -m "Make embedded corpus workflows asynchronous"
```

### Task 3: Convert Rehearsal Model Calls And Retrieval Fan-Out

**Files:**
- Modify: `storylab/rag_lab/rehearsal.py`
- Modify: `tests/test_rehearsal.py`

- [ ] **Step 1: Update rehearsal fakes and model calls in tests**

In `tests/test_rehearsal.py`, import `asyncio` and `AsyncLimits`, and add:

```python
def _run(coro):
    return asyncio.run(coro)
```

Change fake corpus methods to async and accept shared limits:

```python
    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, object] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "corpus_id": corpus_id,
                "query": query,
                "top_k": top_k,
                "filters": filters,
            }
        )
        return [
            RetrievedChunk(
                corpus_id=corpus_id,
                chunk_id="chunk_00001",
                text=self.corpora[corpus_id],
                score=0.1,
                metadata={"corpus_id": corpus_id, "chunk_id": "chunk_00001"},
            )
        ]
```

In every fake `ChatOpenAI` class, make this exact declaration replacement;
retain each existing method body:

```diff
-        def invoke(self, messages: object) -> object:
+        async def ainvoke(self, messages: object) -> object:
```

Wrap existing service operation assertions using `_run(...)`, for example:

```python
    query = _run(service.generate_pre_read_query(actor, _scene()))
    instruction = _run(service.run_read_rehearsal(actors[0], scene))
```

- [ ] **Step 2: Add deterministic concurrent retrieval coverage**

Add a fake whose calls complete in reverse order:

```python
class OrderedAsyncCorpusService:
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.entered = 0
        self.all_entered = asyncio.Event()

    async def retrieve(self, corpus_id, query, top_k=3, filters=None, *, limits=None):
        self.entered += 1
        if self.entered == 2:
            self.all_entered.set()
        await self.release.wait()
        chunk_id = "chunk-a" if query == "query one" else "chunk-b"
        return [RetrievedChunk(corpus_id=corpus_id, chunk_id=chunk_id, text=query)]


def test_retrieval_queries_overlap_and_merge_in_query_plan_order(tmp_path):
    async def scenario() -> list[RetrievedChunk]:
        corpus = OrderedAsyncCorpusService()
        service = RehearsalService(corpus_service=corpus, settings=_settings(tmp_path))
        actor = ActorConfig(
            actor_id="actor-anna",
            character_name="Anna",
            based_on_character="Anna",
            source_corpus_id="corpus-a",
        )
        query = RehearsalQuery(
            query_id="query",
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            scene_id="scene-1",
            items=[
                RehearsalQueryItem(selected_category="a", why_this_category="a", query="query one"),
                RehearsalQueryItem(selected_category="b", why_this_category="b", query="query two"),
            ],
            created_at="2026-05-27T00:00:00+00:00",
        )
        task = asyncio.create_task(service.retrieve_rehearsal_fragments(actor, query))
        await corpus.all_entered.wait()
        corpus.release.set()
        return await task

    chunks = asyncio.run(scenario())
    assert [chunk.chunk_id for chunk in chunks] == ["chunk-a", "chunk-b"]
```

Keep the existing duplicate-chunk tests; after conversion they continue to
prove the original ordered deduplication rule.

- [ ] **Step 3: Run rehearsal tests to verify async behavior is missing**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rehearsal.py -q
```

Expected: FAIL because rehearsal methods still call synchronous `.invoke(...)`
and do not await fake corpus calls.

- [ ] **Step 4: Implement awaited model calls and shared workflow limits**

In `storylab/rag_lab/rehearsal.py`, import:

```python
import asyncio

from storylab.rag_lab.async_limits import AsyncLimits
```

Update `CorpusRetriever`:

```python
class CorpusRetriever(Protocol):
    async def retrieve(
        self,
        corpus_id: str,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]: ...
```

For both generation methods, replace `def` with `async def` and append this
keyword-only parameter after the existing optional inputs:

```python
        *,
        limits: AsyncLimits | None = None,
```

In each method, add this statement before its current settings resolution:

```python
        active_limits = limits or AsyncLimits.from_settings(self.settings)
```

In `generate_pre_read_query(...)`, replace its current `chat.invoke(...)`
assignment with:

```python
        async with active_limits.llm_calls:
            response = await chat.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_prompt),
                ]
            )
```

In `generate_post_read_instruction(...)`, replace its current
`chat.invoke(...)` assignment with the identical awaited block:

```python
        async with active_limits.llm_calls:
            response = await chat.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_prompt),
                ]
            )
```

- [ ] **Step 5: Implement concurrent retrieval with ordered merge**

Change `retrieve_rehearsal_fragments(...)` and `run_read_rehearsal(...)`:

```python
    async def run_read_rehearsal(
        self, actor: ActorConfig, scene: Scene
    ) -> ActorRehearsalInstruction:
        limits = AsyncLimits.from_settings(self.settings)
        query_plan = await self.generate_pre_read_query(actor, scene, limits=limits)
        fragments = await self.retrieve_rehearsal_fragments(
            actor, query_plan, limits=limits
        )
        return await self.generate_post_read_instruction(
            actor=actor,
            scene=scene,
            fragments=fragments,
            limits=limits,
        )

    async def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: RehearsalQuery,
        top_k: int | None = None,
        *,
        limits: AsyncLimits | None = None,
    ) -> list[RetrievedChunk]:
        active_limits = limits or AsyncLimits.from_settings(self.settings)
        resolved_top_k = (
            self.settings.rehearsal_retrieval_top_k if top_k is None else top_k
        )
        candidate_lists = await asyncio.gather(
            *(
                self.corpus_service.retrieve(
                    corpus_id=actor.source_corpus_id,
                    query=item.query,
                    top_k=resolved_top_k,
                    limits=active_limits,
                )
                for item in query_plan.items
            )
        )
        selected: list[RetrievedChunk] = []
        selected_chunk_ids: set[tuple[str, str]] = set()
        for candidates in candidate_lists:
            for chunk in candidates:
                key = (chunk.corpus_id, chunk.chunk_id)
                if key not in selected_chunk_ids:
                    selected.append(chunk)
                    selected_chunk_ids.add(key)
                    break
        return selected
```

- [ ] **Step 6: Run rehearsal tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rehearsal.py tests/test_corpus_service.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/rehearsal.py tests/test_rehearsal.py
```

Expected: PASS.

Commit:

```powershell
git add storylab/rag_lab/rehearsal.py tests/test_rehearsal.py
git commit -m "Run rehearsal generation and retrieval asynchronously"
```

### Task 4: Convert Actor Turns And Sequential Take Generation

**Files:**
- Modify: `storylab/rag_lab/actor_service.py`
- Modify: `storylab/rag_lab/take_manager.py`
- Modify: `tests/test_actor_service.py`
- Modify: `tests/test_take_manager.py`

- [ ] **Step 1: Convert actor and take fakes/tests to async**

In both test modules, import `asyncio` and add:

```python
def _run(coro):
    return asyncio.run(coro)
```

In `tests/test_actor_service.py`, change every `FakeChatOpenAI` and
`FakeChatOllama` invocation method from `invoke` to `ainvoke`; for example:

```python
        async def ainvoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: looks toward the door\nLINE: We should wait."

            return Response()
```

Wrap actor service calls:

```python
    turn = _run(service.generate_turn(_actor(), _instruction()))
```

In `tests/test_take_manager.py`, replace
`FakeActorService.generate_turn(...)` with:

```python
    async def generate_turn(
        self,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
        scene: Scene | None = None,
        recent_dialogue: list[RecentDialogueEntry] | None = None,
        llm_settings: LLMSettings | None = None,
        director_instruction: str = "",
    ) -> ActorTurn:
        self.calls.append(
            ActorCall(
                actor=actor,
                instruction=instruction,
                scene=scene,
                recent_dialogue=list(recent_dialogue or []),
                llm_settings=llm_settings,
                director_instruction=director_instruction,
            )
        )
        turn_number = len(self.calls)
        return ActorTurn(
            raw_reply=f"ACTION: action {turn_number}\nLINE: line {turn_number}",
            action=f"action {turn_number}",
            line=f"line {turn_number}",
        )
```

Wrap each `manager.run_take(...)` call with `_run(...)`.

- [ ] **Step 2: Run focused tests to verify sync actor/take calls fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_actor_service.py tests/test_take_manager.py -q
```

Expected: FAIL because actor and take APIs are still synchronous.

- [ ] **Step 3: Await actor chat generation**

In `storylab/rag_lab/actor_service.py`, import `AsyncLimits`:

```python
from storylab.rag_lab.async_limits import AsyncLimits
```

Change `def generate_turn(` to `async def generate_turn(` and append:

```python
        *,
        limits: AsyncLimits | None = None,
```

Add as its first statement:

```python
        active_limits = limits or AsyncLimits.from_settings(self.settings)
```

Replace its current model invocation assignment with:

```python
        async with active_limits.llm_calls:
            response = await chat.ainvoke(messages)
```

- [ ] **Step 4: Await turns without parallelizing the take loop**

In `storylab/rag_lab/take_manager.py`, change `def run_take(` to
`async def run_take(`. Do not add a limit holder: turns in one take are
deliberately sequential.

Replace the current actor invocation within that unchanged loop with:

```python
            turn = await self.actor_service.generate_turn(
                actor=actor,
                instruction=instruction,
                scene=scene,
                recent_dialogue=recent_dialogue,
                llm_settings=resolved_actor_llm_settings.get(actor.actor_id),
                director_instruction=director_instruction,
            )
```

Do not use `asyncio.gather(...)` in this file; all existing entry construction,
callback, and result-return code stays in the current loop order.

- [ ] **Step 5: Run actor/take tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_actor_service.py tests/test_take_manager.py tests/test_llm_client.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/actor_service.py storylab/rag_lab/take_manager.py tests/test_actor_service.py tests/test_take_manager.py
```

Expected: PASS.

Commit:

```powershell
git add storylab/rag_lab/actor_service.py storylab/rag_lab/take_manager.py tests/test_actor_service.py tests/test_take_manager.py
git commit -m "Await actor turns while preserving take order"
```

### Task 5: Run Session Rehearsals Concurrently And Commit Results Atomically

**Files:**
- Modify: `storylab/rag_lab/session_service.py`
- Modify: `tests/test_session_service.py`

- [ ] **Step 1: Convert session collaborator fakes and existing operation tests**

In `tests/test_session_service.py`, import `asyncio` and `AsyncLimits`, then
add:

```python
def _run(coro):
    return asyncio.run(coro)
```

Change each `FakeRehearsalService` slow-operation declaration to `async def`
and add the keyword-only `limits` input while retaining its current body:

```diff
-    def generate_pre_read_query(
+    async def generate_pre_read_query(
         self,
         actor: ActorConfig,
         scene: Scene,
         *,
         evidence_category_count: int | None = None,
+        limits: AsyncLimits | None = None,
     ) -> RehearsalQuery:

-    def retrieve_rehearsal_fragments(
+    async def retrieve_rehearsal_fragments(
         self,
         actor: ActorConfig,
         query_plan: RehearsalQuery,
         top_k: int | None = None,
+        *,
+        limits: AsyncLimits | None = None,
     ) -> list[RetrievedChunk]:

-    def generate_post_read_instruction(
+    async def generate_post_read_instruction(
         self,
         actor: ActorConfig,
         scene: Scene,
         fragments: list[RetrievedChunk],
+        *,
+        limits: AsyncLimits | None = None,
     ) -> ActorRehearsalInstruction:
```

Make `FakeTakeManager.run_take(...)` async without adding new arguments; take
generation remains sequential and has no shared concurrency resource.

Wrap existing `start_rehearsal(...)` and `run_take(...)` service calls in
`_run(...)`.

Change `FailingRehearsalService.generate_post_read_instruction(...)` to
`async def` and await its parent call:

```python
        return await super().generate_post_read_instruction(actor, scene, fragments)
```

- [ ] **Step 2: Add a no-clock test proving actor pipeline overlap**

Add:

```python
class BlockingRehearsalService(FakeRehearsalService):
    def __init__(self) -> None:
        super().__init__()
        self.active_queries = 0
        self.peak_queries = 0
        self.both_started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate_pre_read_query(self, actor, scene, *, evidence_category_count=None, limits=None):
        self.active_queries += 1
        self.peak_queries = max(self.peak_queries, self.active_queries)
        if self.active_queries == 2:
            self.both_started.set()
        await self.release.wait()
        self.active_queries -= 1
        return await super().generate_pre_read_query(
            actor,
            scene,
            evidence_category_count=evidence_category_count,
            limits=limits,
        )


def test_start_rehearsal_overlaps_actor_pipelines_and_preserves_actor_order(tmp_path):
    async def scenario():
        fake = BlockingRehearsalService()
        service = SessionService(rehearsal_service=fake, runs_dir=tmp_path / "runs")
        session = service.create_from_json_file(_write_session_seed(tmp_path), phase="draft")
        task = asyncio.create_task(service.start_rehearsal(session))
        await fake.both_started.wait()
        fake.release.set()
        ready = await task
        return fake, ready

    fake, ready = asyncio.run(scenario())
    assert fake.peak_queries == 2
    assert [result.actor_id for result in ready.rehearsal_results] == ["fekla", "papa"]
```

Keep the existing failed rerun test after converting it to `asyncio.run(...)`;
it is the atomic failure assertion.

Add a configured actor-pipeline-bound test:

```python
class YieldingRehearsalService(FakeRehearsalService):
    def __init__(self) -> None:
        super().__init__()
        self.active_queries = 0
        self.peak_queries = 0

    async def generate_pre_read_query(self, actor, scene, *, evidence_category_count=None, limits=None):
        self.active_queries += 1
        self.peak_queries = max(self.peak_queries, self.active_queries)
        await asyncio.sleep(0)
        self.active_queries -= 1
        return await super().generate_pre_read_query(
            actor,
            scene,
            evidence_category_count=evidence_category_count,
            limits=limits,
        )


def test_start_rehearsal_obeys_actor_pipeline_limit(tmp_path):
    fake = YieldingRehearsalService()
    settings = Settings(
        project_root=tmp_path,
        max_concurrent_actor_rehearsals=1,
    )
    service = SessionService(
        settings=settings,
        rehearsal_service=fake,
        runs_dir=tmp_path / "runs",
    )
    session = service.create_from_json_file(_write_session_seed(tmp_path), phase="draft")

    asyncio.run(service.start_rehearsal(session))

    assert fake.peak_queries == 1
```

- [ ] **Step 3: Run session tests to verify orchestration is still synchronous**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_session_service.py -q
```

Expected: FAIL because session operations do not await async collaborators and
do not overlap actor pipelines.

- [ ] **Step 4: Change protocols and implement concurrent actor pipelines**

In `storylab/rag_lab/session_service.py`, import `asyncio` and `AsyncLimits`.
Convert the protocol method declarations from `def` to `async def`. Add
`limits: AsyncLimits | None = None` as a keyword-only input on each
`RehearsalRunner` method, matching the fake declarations in Step 1. Convert
`TakeRunner.run_take(...)` to `async def` without a limits argument.

Add:

```python
    async def _rehearse_actor(
        self,
        actor: ActorConfig,
        scene: Scene,
        *,
        top_k: int,
        evidence_category_count: int,
        limits: AsyncLimits,
    ) -> ActorRehearsalResult:
        async with limits.actor_rehearsals:
            query_plan = await self.rehearsal_service.generate_pre_read_query(
                actor,
                scene,
                evidence_category_count=evidence_category_count,
                limits=limits,
            )
            fragments = await self.rehearsal_service.retrieve_rehearsal_fragments(
                actor,
                query_plan,
                top_k=top_k,
                limits=limits,
            )
            instruction = await self.rehearsal_service.generate_post_read_instruction(
                actor,
                scene,
                fragments,
                limits=limits,
            )
        return ActorRehearsalResult(
            actor_id=actor.actor_id,
            source_corpus_id=actor.source_corpus_id,
            status="complete",
            retrieval_top_k=top_k,
            evidence_category_count=evidence_category_count,
            pre_read_query=query_plan,
            retrieved_chunks=fragments,
            post_read_instruction=instruction,
        )
```

Make `start_rehearsal(...)` async and replace the actor loop only after existing
control validation:

```python
        limits = AsyncLimits.from_settings(self.settings)
        results = list(
            await asyncio.gather(
                *(
                    self._rehearse_actor(
                        actor,
                        session.scene,
                        top_k=effective_top_k,
                        evidence_category_count=effective_evidence_category_count,
                        limits=limits,
                    )
                    for actor in session.actors
                )
            )
        )
        session.rehearsal_results = results
```

Because assignment remains after `gather(...)`, a failing actor leaves current
session results and take state intact.

- [ ] **Step 5: Await take execution in the session boundary**

Change `def run_take(` to `async def run_take(` and replace its take-manager
call:

```python
        take_result = await self.take_manager.run_take(
            actors=session.actors,
            instructions=instructions,
            scene=session.scene,
            max_turns=resolved_max_turns,
            actor_llm_settings=actor_llm_settings,
            director_instruction=director_instruction,
            on_turn=on_turn,
        )
```

Leave the remaining state assignments after `take_result` and JSON load/save
methods synchronous.

- [ ] **Step 6: Run session tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_session_service.py tests/test_rehearsal.py tests/test_take_manager.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/session_service.py tests/test_session_service.py
```

Expected: PASS.

Commit:

```powershell
git add storylab/rag_lab/session_service.py tests/test_session_service.py
git commit -m "Run session rehearsal pipelines concurrently"
```

### Task 6: Convert ProducerAgent And Its Tools To Async Execution

**Files:**
- Modify: `storylab/rag_lab/producer_agent.py`
- Modify: `tests/test_producer_agent.py`

- [ ] **Step 1: Convert ProducerAgent test fakes and invocation calls**

In `tests/test_producer_agent.py`, import `asyncio` and add:

```python
def _run(coro):
    return asyncio.run(coro)
```

Make slow fake service methods async while retaining their current bodies:

```diff
-    def start_rehearsal(self, session: CoreSession) -> CoreSession:
+    async def start_rehearsal(self, session: CoreSession) -> CoreSession:

-    def run_take(
+    async def run_take(
         self,
         session: CoreSession,
         director_instruction: str,
         max_turns: int | None = None,
         on_turn: Callable[[RecentDialogueEntry], None] | None = None,
     ) -> CoreSession:
```

Change the fake app:

```python
    async def ainvoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.seen_inputs.append(payload)
        return self.response
```

Change every call from:

```python
    result = agent.invoke("save this")
```

to:

```python
    result = _run(agent.ainvoke("save this"))
```

- [ ] **Step 2: Add one focused same-agent serialization test**

Add a fake agent app which blocks its first invocation:

```python
def test_producer_agent_serializes_concurrent_invocations(tmp_path):
    class BlockingApp:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0
            self.first_entered = asyncio.Event()
            self.release = asyncio.Event()

        async def ainvoke(self, payload):
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.first_entered.set()
            await self.release.wait()
            self.active -= 1
            return {"messages": [AIMessage(content="No action.")]}

    async def scenario() -> int:
        app = BlockingApp()
        agent = ProducerAgent(
            session=_session(),
            session_service=FakeSessionService(),
            settings=_settings(tmp_path),
            agent_app=app,
        )
        first = asyncio.create_task(agent.ainvoke("first"))
        await app.first_entered.wait()
        second = asyncio.create_task(agent.ainvoke("second"))
        await asyncio.sleep(0)
        app.release.set()
        await asyncio.gather(first, second)
        return app.peak

    assert asyncio.run(scenario()) == 1
```

This is runtime safety coverage; it does not authorize concurrent
implementation agents.

- [ ] **Step 3: Run ProducerAgent tests to verify sync agent behavior fails**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_producer_agent.py -q
```

Expected: FAIL because `ProducerAgent.ainvoke(...)` and async tools do not yet
exist.

- [ ] **Step 4: Convert agent execution and service protocols**

In `storylab/rag_lab/producer_agent.py`, import `asyncio`. Change
`ProducerSessionService`:

```python
class ProducerSessionService(Protocol):
    async def start_rehearsal(self, session: CoreSession) -> CoreSession: ...

    async def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> CoreSession: ...
```

Initialize the lock:

```python
        self._invoke_lock = asyncio.Lock()
```

Replace `invoke(...)` with:

```python
    async def ainvoke(
        self,
        user_input: str,
        event_sink: RuntimeEventSink | None = None,
    ) -> ProducerAgentResult:
        async with self._invoke_lock:
            messages = [
                *self.chat_history.messages,
                HumanMessage(content=self._session_state_text()),
                HumanMessage(content=user_input),
            ]
            self._tool_events = []
            self._event_sink = event_sink
            try:
                if self.agent_app is None:
                    self.agent_app = self._build_agent_app()
                output = await self.agent_app.ainvoke({"messages": messages})
                response_messages = self._extract_messages(output)
                tool_calls = self._extract_tool_calls(response_messages)
                if len(tool_calls) > 1 or len(self._started_tool_events()) > 1:
                    message = "ProducerAgent called more than one tool."
                    self._record_history(user_input, message)
                    return ProducerAgentResult(
                        message=message,
                        session=self.session,
                        tool_error=message,
                        tool_events=list(self._tool_events),
                    )
                if not self._tool_events and tool_calls:
                    tool_name, tool_args = tool_calls[0]
                    await self._invoke_tool(tool_name, tool_args)
                started_events = self._started_tool_events()
                final_event = self._final_tool_event()
                tool_name = started_events[0].tool_name if started_events else None
                message = (
                    final_event.message
                    if final_event is not None
                    else self._final_ai_message(response_messages)
                )
                self._record_history(user_input, message)
                return ProducerAgentResult(
                    message=message,
                    session=self.session,
                    tool_name=tool_name,
                    tool_events=list(self._tool_events),
                )
            except Exception as exc:
                message = str(exc)
                logger.warning("ProducerAgent invocation error: %s", message)
                self._record_history(user_input, message)
                return ProducerAgentResult(
                    message=message,
                    session=self.session,
                    tool_error=message,
                    tool_events=list(self._tool_events),
                )
            finally:
                self._event_sink = None
```

This is the complete replacement for the current `invoke(...)` method body.

- [ ] **Step 5: Convert only slow tools to async and await manual dispatch**

Change tool bodies:

```python
        @tool("start_rehearsal")
        async def start_rehearsal() -> str:
            return await self._run_start_rehearsal_tool()
```

For the existing `run_take` tool, change its declaration from `def` to
`async def` and replace only its service assignment:

```diff
-                self.session = self.session_service.run_take(
+                self.session = await self.session_service.run_take(
                     self.session,
                     **run_take_args,
                 )
```

Leave `save_session` synchronous because it performs a small JSON write. Change
`_run_start_rehearsal_tool(...)` from `def` to `async def` and replace only its
service assignment:

```diff
-            self.session = self.session_service.start_rehearsal(self.session)
+            self.session = await self.session_service.start_rehearsal(self.session)
```

Change manual dispatch:

```python
    async def _invoke_tool(self, name: str, args: dict[str, Any]) -> str:
        for tool_item in self.tools:
            if tool_item.name == name:
                return str(await tool_item.ainvoke(args))
        raise ValueError(f"unknown ProducerAgent tool: {name}")
```

- [ ] **Step 6: Run ProducerAgent tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_producer_agent.py -q
.\.venv\Scripts\ruff.exe check storylab/rag_lab/producer_agent.py tests/test_producer_agent.py
```

Expected: PASS.

Commit:

```powershell
git add storylab/rag_lab/producer_agent.py tests/test_producer_agent.py
git commit -m "Make ProducerAgent tools asynchronous"
```

### Task 7: Convert The Explicit Experiment Registry And CLI Runners

**Files:**
- Modify: `scripts/run_experiment.py`
- Modify: `scripts/run_session.py`
- Modify: `scripts/run_producer_agent.py`
- Modify: `tests/test_run_experiment.py`
- Modify: `tests/test_run_session.py`
- Modify: `tests/test_run_producer_agent.py`

- [ ] **Step 1: Convert runner fakes and test entry calls to async**

In each runner test module, import `asyncio` and add:

```python
def _run(coro):
    return asyncio.run(coro)
```

In `tests/test_run_experiment.py`, make fake operation methods async and change:

```python
    output_path = _run(
        _runner(tmp_path, rehearsal_service=service).run(
            "generate_pre_read_query", input_path
        )
    )
```

Use the same `_run(...)` form for every experiment `.run(...)` invocation.

In `tests/test_run_session.py`, make `FakeSessionService.start_rehearsal`
async and wrap script function calls:

```python
    saved_path = _run(
        start_rehearsal_from_draft(input_path, output_path, service=service)
    )
```

In `tests/test_run_producer_agent.py`, change the fake:

```python
    async def ainvoke(self, user_input: str, event_sink=None) -> ProducerAgentResult:
        self.calls.append(user_input)
        if event_sink is not None:
            event_sink.producer_tool_started_event(
                ProducerToolEvent(
                    phase="started",
                    tool_name="run_take",
                    message="Starting take: try it again. Turns: 1.",
                    args={
                        "director_instruction": "try it again",
                        "max_turns": 1,
                    },
                )
            )
        return ProducerAgentResult(
            message="Generated a take.",
            session=self.session,
            tool_name="run_take",
        )
```

and invoke:

```python
    _run(
        run_loop(
            agent,
            input_func=lambda prompt: next(inputs),
            print_func=output.append,
        )
    )
```

- [ ] **Step 2: Run runner tests to verify adapters are still synchronous**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_run_experiment.py tests/test_run_session.py tests/test_run_producer_agent.py -q
```

Expected: FAIL on awaiting current synchronous runner calls.

- [ ] **Step 3: Make the experiment operation registry explicitly async**

In `scripts/run_experiment.py`, import `asyncio` and `Awaitable`, then change
the registry contract:

```python
from collections.abc import Awaitable, Callable


@dataclass(frozen=True)
class OperationSpec:
    argument_types: dict[str, Any]
    defaults: dict[str, Any]
    call: Callable[["ExperimentRunner", dict[str, Any]], Awaitable[Any]]
```

Convert the five registry callback functions:

```python
async def _call_generate_pre_read_query(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.generate_pre_read_query(
        actor=args["actor"],
        scene=args["scene"],
        llm_settings=args["llm_settings"],
        evidence_category_count=args["evidence_category_count"],
    )

async def _call_retrieve_rehearsal_fragments(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.retrieve_rehearsal_fragments(
        actor=args["actor"],
        query_plan=args["query_plan"],
        top_k=args["top_k"],
    )

async def _call_generate_post_read_instruction(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.rehearsal_service.generate_post_read_instruction(
        actor=args["actor"],
        scene=args["scene"],
        fragments=args["fragments"],
        llm_settings=args["llm_settings"],
    )

async def _call_generate_turn(
    runner: ExperimentRunner, args: dict[str, Any]
) -> Any:
    return await runner.actor_service.generate_turn(
        actor=args["actor"],
        instruction=args["instruction"],
        scene=args["scene"],
        recent_dialogue=args["recent_dialogue"],
        llm_settings=args["llm_settings"],
        director_instruction=args["director_instruction"],
    )

async def _call_run_take(runner: ExperimentRunner, args: dict[str, Any]) -> Any:
    return await runner.take_manager.run_take(
        actors=args["actors"],
        instructions=args["instructions"],
        scene=args["scene"],
        max_turns=args["max_turns"],
        actor_llm_settings=args["actor_llm_settings"],
        director_instruction=args["director_instruction"],
    )
```

Change execution:

```python
    async def run(self, operation: str, input_path: Path | str) -> Path:
        raw_input = _load_json(Path(input_path))
        if not isinstance(raw_input, dict):
            raise ValueError("experiment input must be a JSON object")
        resolved_input = self.resolve_operation_input(operation, raw_input)
        result = await self.execute(operation, resolved_input)
        return self.write_output(operation, resolved_input, result)

    async def execute(self, operation: str, resolved_input: dict[str, Any]) -> Any:
        spec = self._operation_spec(operation)
        return await spec.call(self, resolved_input)


def main() -> None:
    args = parse_args()
    output_path = asyncio.run(ExperimentRunner().run(args.operation, args.input))
    print(output_path)
```

Keep the explicit registry and JSON I/O unchanged.

- [ ] **Step 4: Convert the session and ProducerAgent CLI boundaries**

In `scripts/run_session.py`, import `asyncio`, change only operations that
call async service behavior:

```python
class SessionServiceLike(Protocol):
    def create_from_json_file(
        self,
        path: Path | str,
        *,
        phase: SessionStatus,
    ) -> CoreSession: ...

    async def start_rehearsal(self, session: CoreSession) -> CoreSession: ...

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path: ...


async def start_rehearsal_from_draft(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    service: SessionServiceLike | None = None,
) -> Path:
    return await _start_rehearsal_from_json(
        input_path,
        output_path,
        phase="draft",
        service=service,
    )


async def start_rehearsal_from_ready(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    service: SessionServiceLike | None = None,
) -> Path:
    return await _start_rehearsal_from_json(
        input_path,
        output_path,
        phase="ready",
        service=service,
    )


async def _start_rehearsal_from_json(
    input_path: Path | str,
    output_path: Path | str | None,
    *,
    phase: SessionStatus,
    service: SessionServiceLike | None = None,
) -> Path:
    session_service = service or SessionService()
    session = session_service.create_from_json_file(input_path, phase=phase)
    rehearsed_session = await session_service.start_rehearsal(session)
    return session_service.save_to_json_file(rehearsed_session, output_path)

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    operations = {
        "start_rehearsal_from_draft": start_rehearsal_from_draft,
        "start_rehearsal_from_ready": start_rehearsal_from_ready,
    }
    output_path = asyncio.run(
        operations[args.operation](args.input, args.output)
    )
    print(output_path)
```

In `scripts/run_producer_agent.py`, import `asyncio` and convert:

```python
class ProducerAgentLike(Protocol):
    async def ainvoke(
        self,
        user_input: str,
        event_sink: "RuntimeEventSinkLike | None" = None,
    ) -> ProducerAgentResult: ...


async def run_loop(
    agent: ProducerAgentLike,
    *,
    input_func: Callable[[str], str] = input,
    print_func: Callable[[str], None] = print,
) -> None:
    class PrintEventSink:
        def producer_tool_started_event(self, event: ProducerToolEvent) -> None:
            print_func(f"Producer: {event.message}")

        def producer_tool_ended_event(self, event: ProducerToolEvent) -> None:
            return None

        def actor_turn(self, entry: RecentDialogueEntry) -> None:
            return None

    sink = PrintEventSink()
    while True:
        try:
            user_input = input_func("> ")
        except EOFError:
            break
        command = user_input.strip()
        if command.lower() in EXIT_COMMANDS:
            break
        if not command:
            continue
        result = await agent.ainvoke(command, event_sink=sink)
        print_func(f"Producer: {result.message}")
        if result.tool_name is not None:
            print_func(f"[tool] {result.tool_name}")
        if result.tool_error is not None:
            print_func(f"[tool_error] {result.tool_error}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s:%(message)s")
    service = SessionService()
    session = service.create_from_json_file(args.session, phase=args.phase)
    agent = ProducerAgent(session=session, session_service=service)
    asyncio.run(run_loop(agent))
```

- [ ] **Step 5: Run runner tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_run_experiment.py tests/test_run_session.py tests/test_run_producer_agent.py -q
.\.venv\Scripts\ruff.exe check scripts tests/test_run_experiment.py tests/test_run_session.py tests/test_run_producer_agent.py
```

Expected: PASS.

Commit:

```powershell
git add scripts/run_experiment.py scripts/run_session.py scripts/run_producer_agent.py tests/test_run_experiment.py tests/test_run_session.py tests/test_run_producer_agent.py
git commit -m "Run command-line workflows through async services"
```

### Task 8: Adapt The Streamlit Worker To The Async Agent Boundary

**Files:**
- Modify: `char_lab_streamlit/app.py`
- Modify: `tests/test_char_lab_app.py`

- [ ] **Step 1: Add a worker bridge test**

In `tests/test_char_lab_app.py`, add:

```python
def test_invoke_agent_worker_runs_async_agent_and_queues_result() -> None:
    event_queue: Queue[dict[str, Any]] = Queue()

    class FakeAgent:
        async def ainvoke(self, prompt: str, event_sink=None) -> ProducerAgentResult:
            assert prompt == "run it"
            return _result()

    app._invoke_agent_worker(FakeAgent(), "run it", event_queue)

    item = event_queue.get_nowait()
    assert item["kind"] == "result"
    assert item["result"] == _result()
```

- [ ] **Step 2: Run the UI test to verify the worker calls the old method**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_char_lab_app.py -q
```

Expected: FAIL because `_invoke_agent_worker(...)` calls `agent.invoke(...)`.

- [ ] **Step 3: Run the async agent inside the existing worker thread**

In `char_lab_streamlit/app.py`, import `asyncio` and change the worker body:

```python
import asyncio


def _invoke_agent_worker(
    agent: ProducerAgent,
    prompt: str,
    event_queue: Queue[dict[str, Any]],
) -> None:
    try:
        result = asyncio.run(
            agent.ainvoke(prompt, event_sink=QueueRuntimeEventSink(event_queue))
        )
    except Exception as exc:  # pragma: no cover - defensive thread boundary
        event_queue.put({"kind": "fatal_error", "message": str(exc)})
        return
    event_queue.put({"kind": "result", "result": result, "agent": agent})
```

Keep the current pending-input guard, thread, queue, and UI event ordering. Do
not add streaming or cancellation controls.

- [ ] **Step 4: Run UI tests and commit**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_char_lab_app.py tests/test_char_lab_state.py tests/test_char_lab_components.py -q
.\.venv\Scripts\ruff.exe check char_lab_streamlit/app.py tests/test_char_lab_app.py
```

Expected: PASS.

Commit:

```powershell
git add char_lab_streamlit/app.py tests/test_char_lab_app.py
git commit -m "Bridge Streamlit worker to async ProducerAgent"
```

### Task 9: Document Async Runtime Behavior And Run Full Verification

**Files:**
- Modify: `README.md`
- Review: `settings.json`
- Review: `docs/superpowers/specs/2026-05-27-async-first-corpus-runtime-refactor-design.md`

- [ ] **Step 1: Update README runtime and settings guidance**

In `README.md`, add an `async_limits` object to the displayed `settings.json`
sample:

```json
  "async_limits": {
    "max_concurrent_actor_rehearsals": 2,
    "max_concurrent_llm_calls": 2,
    "max_concurrent_retrievals": 3,
    "max_concurrent_ingestions": 1
  }
```

Add the following short runtime note near the corpus/session execution
instructions:

```markdown
Runtime LLM and corpus workflows use asynchronous service APIs. Rehearsal can
overlap independent actors and retrieval queries while take dialogue remains
sequential. Corpora remain embedded local Chroma stores; index creation and
similarity search execute in bounded worker threads rather than requiring a
Chroma server.
```

- [ ] **Step 2: Run all normal verification commands**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pyright.exe
```

Expected: all commands PASS. If a command fails, fix implementation or its
directly affected test before continuing; do not loosen provenance, sequential
take, or operation-registry requirements.

- [ ] **Step 3: Confirm only intended files are tracked for the refactor**

Run:

```powershell
git status --short
git diff --stat
```

Expected: no modifications outside the files named by this plan. The existing
untracked `runs/sessions/new format.json` and
`storylab/rag_lab/Untitled-1.md` may still appear and must remain uncommitted.

- [ ] **Step 4: Commit documentation and final verification state**

```powershell
git add README.md
git commit -m "Document async corpus and runtime execution"
```

## Plan Self-Review Checklist

- [ ] All generative model call sites (`rehearsal`, `actor`, `ProducerAgent`)
  have tasks converting `.invoke(...)` to awaited execution.
- [ ] Corpus ingestion and retrieval remain embedded Chroma and are offloaded,
  not redesigned as server-backed storage.
- [ ] Rehearsal actor pipelines and retrieval calls are concurrent with
  deterministic ordered persistence.
- [ ] Take turns remain sequential.
- [ ] Session rehearsal replacement remains atomic on failure.
- [ ] ProducerAgent runtime invocations are serialized; implementation tasks
  are explicitly not assigned to concurrent agents.
- [ ] The explicit experiment operation registry remains explicit.
- [ ] The Streamlit event queue remains the UI runtime event boundary.
- [ ] No new asynchronous test dependency or speculative runtime feature is
  introduced.
