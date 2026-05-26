# Rehearsal Results Persistence Design

## Summary

Replace the session's standalone `rehearsal_instructions` list with
latest-only, per-actor `ActorRehearsalResult` records. Each newly generated
record preserves the complete rehearsal pipeline output for one actor:

- the effective rehearsal controls used for that actor
- the Director pre-read query
- the retrieved source chunks
- the Director post-read instruction used by take generation

Add editable session-level `rehearsal_evidence_category_count` alongside the
existing `rehearsal_top_k`. Treat these fields as requested controls for the
next rehearsal run, while each stored result records the effective values that
actually produced it.

Saved legacy sessions that contain only `rehearsal_instructions` remain usable.
They are migrated in memory when loaded into partial `ActorRehearsalResult`
records that retain the post-read instructions but explicitly do not claim
missing upstream provenance.

## Goals

- Persist the latest pre-read query and retrieved source chunks for each actor
  in session JSON.
- Keep retrieved chunks paired with their actor, selected corpus, and generated
  post-read instruction.
- Make evidence category count editable and session-scoped in the same
  practical way as retrieval top-k.
- Use `ActorRehearsalResult.post_read_instruction` as the only saved
  take-facing rehearsal instruction.
- Preserve the ability to load existing ready and completed saved sessions and
  generate further takes from their retained instructions.
- Replace session rehearsal results only after a complete rerun succeeds for
  every actor.

## Non-Goals

- No rehearsal history or multiple saved rehearsal versions inside one
  session.
- No reconstruction of missing pre-read queries or retrieved chunk content
  from legacy saved sessions.
- No automatic rewriting of a legacy JSON file merely because it was loaded.
- No separate `RehearsalSettings` model for two scalar session controls.
- No change to corpus storage or mixing generated data into the corpus vector
  store.
- No new experiment operations or separate experiment input object templates.

## Existing Behavior

`CoreSession` currently stores `rehearsal_top_k` and a flat
`rehearsal_instructions` list. During `SessionService.start_rehearsal()`, each
actor's `RehearsalQuery` and `list[RetrievedChunk]` exist only as local
variables. Once the post-read instruction is generated, the query and chunks
are discarded.

`RehearsalService.generate_pre_read_query()` already supplies
`evidence_category_count` to its prompt and validates that the response has
that number of query items. However, it takes the value only from global
`Settings.rehearsal_pre_read_query_count`; unlike retrieval `top_k`, the
session cannot override or save it.

Saved session files in `runs/sessions/` contain final instructions and
`supporting_sources`, but do not contain the original query plan, retrieved
chunk text, score or metadata, or the evidence category count used. These
values cannot be faithfully recreated during migration.

## Domain Model

Add a per-actor aggregate to `storylab/rag_lab/models.py`:

```python
RehearsalResultStatus = Literal["complete", "legacy_instruction_only"]


class ActorRehearsalResult(BaseModel):
    actor_id: str
    source_corpus_id: str
    status: RehearsalResultStatus

    retrieval_top_k: int | None = None
    evidence_category_count: int | None = None

    pre_read_query: RehearsalQuery | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    post_read_instruction: ActorRehearsalInstruction
```

`post_read_instruction` is not a legacy fallback. It is the current final
output of rehearsal and the instruction supplied to an actor during a take.
The legacy distinction applies only to whether the earlier query and
retrieval evidence were retained.

Change `CoreSession`:

```python
class CoreSession(BaseModel):
    ...
    rehearsal_top_k: int | None = None
    rehearsal_evidence_category_count: int | None = None
    rehearsal_results: list[ActorRehearsalResult] = Field(default_factory=list)
    ...
```

Remove `CoreSession.rehearsal_instructions`. The existing
`rehearsal_save_paths` field is unchanged because this feature does not alter
its lifecycle.

### Why Two Session Integers

The session already models `rehearsal_top_k` as one editable scalar.
`rehearsal_evidence_category_count` is the matching editable scalar for
pre-read generation. A wrapper model would add navigation and migration work
without creating a useful boundary.

### Why Effective Values Are Also In Results

Session settings describe the controls to use on the next run and may later be
edited. Each `ActorRehearsalResult` therefore stores the actual values used to
produce its query, chunks, and instruction. A saved result remains
inspectable even after its session controls change.

## Result Validation

`ActorRehearsalResult` validates its own provenance boundary.

For `status="complete"`:

- `retrieval_top_k` and `evidence_category_count` are present and greater than
  zero.
- `pre_read_query` is present.
- `pre_read_query.actor_id` equals `actor_id`.
- `pre_read_query.source_corpus_id` equals `source_corpus_id`.
- Every retrieved chunk has `corpus_id == source_corpus_id`.
- Every post-read supporting source has matching `actor_id` and `corpus_id`.
- Each post-read supporting source identifies a chunk present in
  `retrieved_chunks`.

A completed retrieval may return `[]`; an empty `retrieved_chunks` list is a
valid exact result and must not make a complete result invalid. With no
retrieved chunks, a post-read instruction may also have no supporting sources.
The result's explicit actor and corpus fields provide take-time ownership.

For `status="legacy_instruction_only"`:

- `pre_read_query` is `None`.
- `retrieved_chunks` is empty.
- `retrieval_top_k` and `evidence_category_count` are `None`, because their
  effective historic values are not known from old saves.
- Existing supporting sources, when present, must not conflict with the
  result's actor and corpus ownership.

At the session service boundary, `ready` and `take_completed` sessions must
contain exactly one rehearsal result for each configured actor. Results must
also refer to the actor's selected source corpus, and a complete result's
`pre_read_query.scene_id` must match the session scene. Draft sessions may have
no results.

## Rehearsal Data Flow

`SessionService.start_rehearsal()` remains the owner of session rehearsal
lifecycle. For one invocation it resolves:

```python
effective_top_k = (
    session.rehearsal_top_k
    if session.rehearsal_top_k is not None
    else settings.rehearsal_retrieval_top_k
)
effective_evidence_category_count = (
    session.rehearsal_evidence_category_count
    if session.rehearsal_evidence_category_count is not None
    else settings.rehearsal_pre_read_query_count
)
```

It then runs each actor separately against that actor's selected corpus:

```python
query = rehearsal_service.generate_pre_read_query(
    actor,
    session.scene,
    evidence_category_count=effective_evidence_category_count,
)
chunks = rehearsal_service.retrieve_rehearsal_fragments(
    actor,
    query,
    top_k=effective_top_k,
)
instruction = rehearsal_service.generate_post_read_instruction(
    actor,
    session.scene,
    chunks,
)
```

For each actor it constructs:

```python
ActorRehearsalResult(
    actor_id=actor.actor_id,
    source_corpus_id=actor.source_corpus_id,
    status="complete",
    retrieval_top_k=effective_top_k,
    evidence_category_count=effective_evidence_category_count,
    pre_read_query=query,
    retrieved_chunks=chunks,
    post_read_instruction=instruction,
)
```

The service collects results locally. Only after every actor succeeds does it:

- replace `session.rehearsal_results` with the new latest-only results
- clear latest take state
- set `status = "ready"`
- update `updated_at`

If query generation, retrieval, or post-read instruction generation fails for
any actor, the session's existing rehearsal results and latest take state are
left intact.

## Rehearsal Service API

Change the pre-read method signature:

```python
def generate_pre_read_query(
    self,
    actor: ActorConfig,
    scene: Scene,
    llm_settings: LLMSettings | None = None,
    evidence_category_count: int | None = None,
) -> RehearsalQuery:
    ...
```

When `evidence_category_count` is omitted, the method resolves it from
`Settings.rehearsal_pre_read_query_count`. It uses that resolved value in both
places that must agree:

- the `evidence_category_count` supplied in the runtime human prompt
- the expected number of parsed query items

The new argument follows the existing `llm_settings` argument so existing
positional calls keep their current meaning. Session and experiment callers
pass the new value by keyword.

`retrieve_rehearsal_fragments()` retains its current optional `top_k`
resolution behavior. `run_read_rehearsal()` remains available for direct
service use and may rely on settings defaults when no session controls are
involved.

## Take Generation

`SessionService.run_take()` resolves one result per actor, in actor list order,
and passes:

```python
[result.post_read_instruction for result in matched_results]
```

to `TakeManager`. It no longer reads `session.rehearsal_instructions`.

Both complete and migrated legacy results are valid take inputs. A migrated
legacy result contains the original final post-read instruction, even though
its upstream provenance is incomplete.

## Legacy Session Migration

`SessionService.create_from_json_file()` is the only legacy migration
boundary. It reads the raw JSON payload before `CoreSession` validation.

For a payload with `rehearsal_instructions` and without
`rehearsal_results`:

1. Validate each legacy instruction as `ActorRehearsalInstruction`.
2. Determine its actor and source corpus from its existing supporting source
   references.
3. Create one partial result:

```python
ActorRehearsalResult(
    actor_id=actor_id,
    source_corpus_id=corpus_id,
    status="legacy_instruction_only",
    pre_read_query=None,
    retrieved_chunks=[],
    post_read_instruction=instruction,
)
```

4. Replace the legacy field in the in-memory payload with
   `rehearsal_results`.
5. Validate the migrated `CoreSession` normally.

Legacy ready or completed sessions whose instructions do not identify exactly
one configured actor and that actor's selected corpus are rejected instead of
being paired heuristically. A payload containing both
`rehearsal_instructions` and `rehearsal_results` is rejected as ambiguous.

Loading does not write back to disk. Calling `save_to_json_file()` on a
migrated session serializes only `rehearsal_results`, completing migration for
that saved copy. Rerunning rehearsal replaces all legacy partial results with
complete current results.

## Streamlit Integration

The setup form gains one editable field beside `Rehearsal top k`:

- `Rehearsal evidence category count`

`EditableSessionConfig`, form state collection, validation, construction, and
resume logic include `rehearsal_evidence_category_count`. New UI-created
sessions default it from `settings.rehearsal_pre_read_query_count`, mirroring
the current handling of retrieval top-k.

Read-only session summaries change from instruction counts to result counts.
The per-actor panel reads each result's `post_read_instruction` and can
distinguish legacy records from complete records using `status`. No UI is
required in this change to display full retrieved text or query bodies; they
must be present in saved JSON and available for later inspection features.

## ProducerAgent Integration

`ProducerAgent` keeps the same tool surface. Its rehearsal success message,
session state text, and take readiness check read `session.rehearsal_results`.
Readiness requires one result per actor with a usable
`post_read_instruction`, regardless of whether each result is complete or
migrated legacy data.

The ProducerAgent does not put queries, chunks, or instructions into its chat
history.

## Experiment Runner Integration

Keep the approved operation registry and existing operation set. Extend only
the `generate_pre_read_query` operation envelope:

```json
{
  "actor": {},
  "scene": {},
  "evidence_category_count": null,
  "llm_settings": null
}
```

`null` continues to mean use the configured settings fallback. The
`generate_pre_read_query_input.json` template is updated accordingly.
Experiment outputs continue to log the resolved operation input and result;
session persistence is separate from experiment output logging.

## Serialization And Saved JSON

A newly rehearsed saved session contains:

```json
{
  "rehearsal_top_k": 3,
  "rehearsal_evidence_category_count": 3,
  "rehearsal_results": [
    {
      "actor_id": "fekla",
      "source_corpus_id": "chekhov-darling-openai",
      "status": "complete",
      "retrieval_top_k": 3,
      "evidence_category_count": 3,
      "pre_read_query": {},
      "retrieved_chunks": [],
      "post_read_instruction": {}
    }
  ]
}
```

The empty chunks array shown above is intentional: it records a completed
retrieval that yielded no chunks. New saves do not include the removed
`rehearsal_instructions` field.

## Affected Components

- `storylab/rag_lab/models.py`
  - Add `ActorRehearsalResult` and status type.
  - Replace session instruction storage with results.
  - Add editable evidence category count.

- `storylab/rag_lab/rehearsal.py`
  - Accept and resolve explicit pre-read evidence category count.

- `storylab/rag_lab/session_service.py`
  - Create complete results atomically.
  - Migrate legacy saved session payloads during load.
  - Resolve take instructions from results.

- `storylab/rag_lab/producer_agent.py`
  - Read result counts and readiness from results.

- `char_lab_streamlit/session_builder.py`
  - Round-trip the new editable control and preserve results when resuming.

- `char_lab_streamlit/state.py` and `char_lab_streamlit/components.py`
  - Add the setup field and render result-based summaries.

- `scripts/run_experiment.py`
  - Accept optional evidence category count on the existing pre-read
    operation.

- `experiment_input_templates/generate_pre_read_query_input.json`
  - Expose that optional operation input.

## Testing

Add or update focused tests for:

- model validation for complete results, legacy results, corpus/actor
  mismatches, and complete results with empty chunk lists
- explicit `evidence_category_count` prompt input and parsed-item validation
  in `RehearsalService`
- settings fallback when no explicit evidence count is supplied
- atomic latest-only replacement of results after successful rehearsal
- preservation of existing results and latest take state after a failed
  rehearsal rerun
- per-actor/corpus result isolation
- legacy instruction-only saved session migration on load
- use of migrated legacy results for new take generation
- new-schema JSON save and reload without `rehearsal_instructions`
- rejection of ambiguous payloads containing old and new rehearsal fields
- Streamlit setup round-trip and result-based summary rendering
- ProducerAgent rehearsal readiness and summary behavior
- experiment runner acceptance of optional evidence category count

Run the normal project verification after implementation:

```powershell
pytest -q
ruff check .
pyright
```

## Implementation Boundary

This is a cross-consumer data-model migration but remains scoped to rehearsal
state ownership and its direct consumers. It should not introduce session
history, state-loading managers, generalized context builders, new actor
tools, or unrelated prompt and corpus changes.
