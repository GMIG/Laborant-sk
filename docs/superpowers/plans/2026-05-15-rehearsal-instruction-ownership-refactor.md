# Rehearsal Instruction Ownership Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `ActorRehearsalInstruction` explicitly own `actor_id` and `corpus_id`, with no backward compatibility for saved rehearsal JSON that omits those fields.

**Architecture:** Move actor/corpus ownership from implicit "first supporting source" inference to explicit top-level instruction fields. Keep `SourceReference.actor_id` and `SourceReference.corpus_id` as provenance labels, and validate that all supporting sources match the instruction owner. Update service/script callers to use `instruction.actor_id` and `instruction.corpus_id` directly. Rehearsal saves without direct instruction ownership are invalid.

**Tech Stack:** Python, Pydantic v2 model validators, pytest, ruff, pyright.

---

## File Structure

- Modify `storylab/rag_lab/models.py`
  - Add `actor_id` and `corpus_id` to `ActorRehearsalInstruction`.
  - Add consistency validator to reject mismatched supporting source actor/corpus ids.

- Modify `storylab/rag_lab/rehearsal.py`
  - Populate explicit `actor_id` and `corpus_id` when generating post-read instructions.

- Modify `storylab/rag_lab/session_service.py`
  - Remove `_first_source()` and `_instruction_actor_id()`.
  - Use `instruction.actor_id` and `instruction.corpus_id` directly.
  - Let `ActorRehearsalInstruction.model_validate()` reject rehearsal saves whose instruction payload omits direct ownership fields.

- Modify `scripts/run_actor_turn.py`
  - Use `instruction.actor_id` / `instruction.corpus_id` instead of first supporting source fallback.
  - Remove first-source ownership fallback; saves without explicit instruction ownership are invalid.

- Modify `scripts/run_take.py`
  - Use `instruction.actor_id` / `instruction.corpus_id` when loading post-read actor inputs.

- Modify tests that construct `ActorRehearsalInstruction`
  - Update helpers to include direct `actor_id` and `corpus_id`.
  - Add model required-field and consistency tests.

---

### Task 1: Add Explicit Instruction Ownership Fields

**Files:**
- Modify: `storylab/rag_lab/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Add failing model tests**

Append these tests to `tests/test_models.py`:

```python
import pytest
from pydantic import ValidationError

from storylab.rag_lab.models import ActorRehearsalInstruction, SourceReference


def test_actor_rehearsal_instruction_accepts_explicit_owner_fields():
    instruction = ActorRehearsalInstruction(
        instruction_id="instruction-fekla",
        actor_id="fekla",
        corpus_id="chekhov",
        instruction="Hold the pressure without quoting the source.",
        supporting_sources=[
            SourceReference(
                actor_id="fekla",
                corpus_id="chekhov",
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-15T00:00:00+00:00",
    )

    assert instruction.actor_id == "fekla"
    assert instruction.corpus_id == "chekhov"


def test_actor_rehearsal_instruction_requires_explicit_owner_fields():
    with pytest.raises(ValidationError, match="actor_id"):
        ActorRehearsalInstruction(
            instruction_id="instruction-fekla",
            instruction="Hold the pressure without quoting the source.",
            supporting_sources=[
                SourceReference(
                    actor_id="fekla",
                    corpus_id="chekhov",
                    chunk_id="chunk_00001",
                )
            ],
            created_at="2026-05-15T00:00:00+00:00",
        )


def test_actor_rehearsal_instruction_rejects_source_actor_mismatch():
    with pytest.raises(ValidationError, match="supporting source actor_id"):
        ActorRehearsalInstruction(
            instruction_id="instruction-fekla",
            actor_id="fekla",
            corpus_id="chekhov",
            instruction="Hold the pressure without quoting the source.",
            supporting_sources=[
                SourceReference(
                    actor_id="papa",
                    corpus_id="chekhov",
                    chunk_id="chunk_00001",
                )
            ],
            created_at="2026-05-15T00:00:00+00:00",
        )


def test_actor_rehearsal_instruction_rejects_source_corpus_mismatch():
    with pytest.raises(ValidationError, match="supporting source corpus_id"):
        ActorRehearsalInstruction(
            instruction_id="instruction-fekla",
            actor_id="fekla",
            corpus_id="chekhov",
            instruction="Hold the pressure without quoting the source.",
            supporting_sources=[
                SourceReference(
                    actor_id="fekla",
                    corpus_id="doyle",
                    chunk_id="chunk_00001",
                )
            ],
            created_at="2026-05-15T00:00:00+00:00",
        )
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
pytest tests/test_models.py -q
```

Expected: failure because `ActorRehearsalInstruction` does not expose `actor_id` or `corpus_id`.

- [ ] **Step 3: Implement model fields and validators**

In `storylab/rag_lab/models.py`, update imports:

```python
from pydantic import BaseModel, ConfigDict, Field, model_validator
```

Replace `ActorRehearsalInstruction` with:

```python
class ActorRehearsalInstruction(BaseModel):
    instruction_id: str
    actor_id: str
    corpus_id: str
    instruction: str
    supporting_sources: list[SourceReference]
    created_at: str
    raw_response: str | None = None

    @model_validator(mode="after")
    def _validate_sources_match_owner(self) -> ActorRehearsalInstruction:
        for source in self.supporting_sources:
            if source.actor_id != self.actor_id:
                raise ValueError("supporting source actor_id must match instruction actor_id")
            if source.corpus_id != self.corpus_id:
                raise ValueError("supporting source corpus_id must match instruction corpus_id")
        return self
```

- [ ] **Step 4: Run focused model tests**

Run:

```powershell
pytest tests/test_models.py -q
```

Expected: all `tests/test_models.py` tests pass.

- [ ] **Step 5: Commit**

Run:

```powershell
git add storylab/rag_lab/models.py tests/test_models.py
git commit -m "Add explicit rehearsal instruction ownership"
```

---

### Task 2: Populate Ownership In Rehearsal Generation

**Files:**
- Modify: `storylab/rag_lab/rehearsal.py`
- Modify: `tests/test_rehearsal.py`
- Modify: `tests/test_run_post_read.py`
- Modify: `tests/test_run_rehearsal_instruction.py`

- [ ] **Step 1: Add assertions for generated instruction ownership**

In `tests/test_rehearsal.py`, find the test that asserts `instruction.supporting_sources` after `generate_post_read_instruction`. Add:

```python
assert instruction.actor_id == "actor-anna"
assert instruction.corpus_id == "corpus-anna"
```

Use the actor id and corpus id already present in that test's `ActorConfig`.

In preset/multi-actor rehearsal assertions, add matching checks:

```python
assert anna_instruction.actor_id == "actor-anna"
assert anna_instruction.corpus_id == "corpus-anna"
assert vronsky_instruction.actor_id == "actor-vronsky"
assert vronsky_instruction.corpus_id == "corpus-vronsky"
```

Use the exact ids from the existing test fixtures.

- [ ] **Step 2: Run rehearsal tests to verify failures where output payloads omit fields**

Run:

```powershell
pytest tests/test_rehearsal.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py -q
```

Expected: failures in assertions or serialized payload comparisons that need explicit `actor_id` and `corpus_id`.

- [ ] **Step 3: Populate fields in `RehearsalService.generate_post_read_instruction`**

In `storylab/rag_lab/rehearsal.py`, update the `ActorRehearsalInstruction(...)` construction:

```python
return ActorRehearsalInstruction(
    instruction_id=_new_id("instruction"),
    actor_id=actor.actor_id,
    corpus_id=actor.source_corpus_id,
    instruction=instruction,
    supporting_sources=_source_references(actor, fragments),
    created_at=_utc_now(),
    raw_response=raw_response,
)
```

- [ ] **Step 4: Update serialized payload expectations**

Where tests assert serialized instruction dictionaries, update expected payloads to include:

```python
"actor_id": "<actor id from fixture>",
"corpus_id": "<source corpus id from fixture>",
```

Place these fields next to `"instruction_id"` in expected dictionaries.

- [ ] **Step 5: Run rehearsal tests**

Run:

```powershell
pytest tests/test_rehearsal.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit**

Run:

```powershell
git add storylab/rag_lab/rehearsal.py tests/test_rehearsal.py tests/test_run_post_read.py tests/test_run_rehearsal_instruction.py
git commit -m "Populate rehearsal instruction ownership"
```

---

### Task 3: Remove First-Source Ownership Inference From SessionService

**Files:**
- Modify: `storylab/rag_lab/session_service.py`
- Modify: `tests/test_session_service.py`

- [ ] **Step 1: Add session service assertions for direct ownership use**

In `tests/test_session_service.py`, update `_instruction()`:

```python
def _instruction(actor_id: str, corpus_id: str) -> ActorRehearsalInstruction:
    return ActorRehearsalInstruction(
        instruction_id=f"{actor_id}-instruction",
        actor_id=actor_id,
        corpus_id=corpus_id,
        instruction=f"Instruction for {actor_id}.",
        supporting_sources=[
            SourceReference(
                actor_id=actor_id,
                corpus_id=corpus_id,
                chunk_id="chunk_00001",
            )
        ],
        created_at="2026-05-14T00:00:00+00:00",
    )
```

Update `FakeRehearsalService.generate_post_read_instruction()` similarly:

```python
return ActorRehearsalInstruction(
    instruction_id=f"{actor.actor_id}-instruction-{self.version}",
    actor_id=actor.actor_id,
    corpus_id=actor.source_corpus_id,
    instruction=f"Instruction v{self.version} for {actor.actor_id}.",
    supporting_sources=[
        SourceReference(
            actor_id=actor.actor_id,
            corpus_id=actor.source_corpus_id,
            chunk_id="chunk_00001",
        )
    ],
    created_at="2026-05-14T00:00:00+00:00",
)
```

Add a focused failure case:

```python
def test_run_take_rejects_wrong_instruction_actor_id(tmp_path):
    service, _, _ = _service(tmp_path)
    session = service.create_from_json_file(_write_session_seed(tmp_path))
    session.rehearsal_instructions = [
        _instruction("fekla", "chekhov"),
        ActorRehearsalInstruction(
            instruction_id="wrong-instruction",
            actor_id="not-papa",
            corpus_id="doyle",
            instruction="Wrong instruction.",
            supporting_sources=[
                SourceReference(
                    actor_id="not-papa",
                    corpus_id="doyle",
                    chunk_id="chunk_00001",
                )
            ],
            created_at="2026-05-14T00:00:00+00:00",
        ),
    ]

    with pytest.raises(ValueError, match="one rehearsal instruction per actor"):
        service.run_take(session, director_instruction="try again")
```

- [ ] **Step 2: Run session service tests**

Run:

```powershell
pytest tests/test_session_service.py -q
```

Expected: tests pass after Task 1 and Task 2 changes, but implementation still contains redundant helpers.

- [ ] **Step 3: Refactor `session_service.py`**

Remove these imports and helpers from `storylab/rag_lab/session_service.py`:

```python
SourceReference,
```

```python
def _first_source(
    instruction: ActorRehearsalInstruction,
) -> SourceReference | None:
    return instruction.supporting_sources[0] if instruction.supporting_sources else None


def _instruction_actor_id(instruction: ActorRehearsalInstruction) -> str | None:
    first_source = _first_source(instruction)
    return first_source.actor_id if first_source is not None else None
```

Update `_instructions_by_actor()`:

```python
def _instructions_by_actor(
    self,
    session: CoreSession,
) -> dict[str, ActorRehearsalInstruction]:
    if len(session.rehearsal_instructions) != len(session.actors):
        raise ValueError("one rehearsal instruction per actor is required")

    instructions_by_actor = {
        instruction.actor_id: instruction
        for instruction in session.rehearsal_instructions
    }
    actor_ids = {actor.actor_id for actor in session.actors}
    if set(instructions_by_actor) != actor_ids:
        raise ValueError("one rehearsal instruction per actor is required")
    return instructions_by_actor
```

Update `_load_rehearsal_log()`:

```python
instruction = ActorRehearsalInstruction.model_validate(instruction_payload)
actor_id = input_info.get("actor_id") or instruction.actor_id
source_corpus_id = input_info.get("source_corpus_id") or instruction.corpus_id
```

Remove the `first_source = _first_source(instruction)` line and the fallback expressions that read `first_source.actor_id` or `first_source.corpus_id`.

- [ ] **Step 4: Run session service tests**

Run:

```powershell
pytest tests/test_session_service.py -q
```

Expected: all session service tests pass. A rehearsal save whose `instruction` object omits `actor_id` or `corpus_id` now fails during `ActorRehearsalInstruction.model_validate()`.

- [ ] **Step 5: Commit**

Run:

```powershell
git add storylab/rag_lab/session_service.py tests/test_session_service.py
git commit -m "Use explicit instruction ownership in sessions"
```

---

### Task 4: Update Script Loaders And Inline Constructors

**Files:**
- Modify: `scripts/run_actor_turn.py`
- Modify: `scripts/run_take.py`
- Modify: `scripts/run_rag_lab.py`
- Modify: tests for these scripts

- [ ] **Step 1: Update inline instruction constructors**

In `scripts/run_rag_lab.py`, update the inline `ActorRehearsalInstruction` construction:

```python
instruction = ActorRehearsalInstruction(
    instruction_id="instruction-inline",
    actor_id="actor-experiment",
    corpus_id=args.corpus_id,
    instruction=args.director_instruction,
    supporting_sources=[
        SourceReference(
            actor_id="actor-experiment",
            corpus_id=args.corpus_id,
            chunk_id=chunk.chunk_id,
        )
        for chunk in retrieved_chunks
    ],
    created_at=_utc_now(),
)
```

Use the actual variable names in the file for `args`, `chunk`, and timestamp helper.

In `scripts/run_actor_turn.py`, update inline instruction construction in `build_actor_turn_experiment()` or the current inline branch:

```python
instruction=ActorRehearsalInstruction(
    instruction_id=instruction_id,
    actor_id=actor_id,
    corpus_id=source_corpus_id,
    instruction=actor_instructions,
    supporting_sources=parse_supporting_sources_json(supporting_sources_json),
    created_at=_utc_now(),
)
```

Use the existing timestamp helper if present; otherwise keep the existing `created_at` expression.

- [ ] **Step 2: Replace first-source ownership fallback in script loaders**

In `scripts/run_actor_turn.py`, keep `_first_supporting_source()` only if other metadata still needs it. For actor/corpus ownership, prefer:

```python
actor_id = instruction.actor_id
source_corpus_id = (
    _optional_text(input_payload.get("source_corpus_id"))
    or instruction.corpus_id
)
```

In `scripts/run_take.py`, update `_load_post_read_actor_input()`:

```python
actor_id = instruction.actor_id
source_corpus_id = instruction.corpus_id
```

Remove `_first_supporting_source()` from `scripts/run_take.py` if it becomes unused.

- [ ] **Step 3: Update script tests**

In these tests, update helper-created `ActorRehearsalInstruction(...)` calls to include `actor_id` and `corpus_id`:

```text
tests/test_run_actor_turn.py
tests/test_run_take.py
tests/test_run_preset_rehearsal_and_take.py
tests/test_take_manager.py
tests/test_actor_service.py
tests/test_producer_agent.py
```

For each helper, use the same ids already passed into the `SourceReference`.

- [ ] **Step 4: Run script and service tests**

Run:

```powershell
pytest tests/test_run_actor_turn.py tests/test_run_take.py tests/test_run_preset_rehearsal_and_take.py tests/test_take_manager.py tests/test_actor_service.py tests/test_producer_agent.py -q
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit**

Run:

```powershell
git add scripts/run_actor_turn.py scripts/run_take.py scripts/run_rag_lab.py tests/test_run_actor_turn.py tests/test_run_take.py tests/test_run_preset_rehearsal_and_take.py tests/test_take_manager.py tests/test_actor_service.py tests/test_producer_agent.py
git commit -m "Update instruction ownership call sites"
```

---

### Task 5: Full Verification And Cleanup

**Files:**
- Review: `storylab/rag_lab/session_service.py`
- Review: `scripts/run_actor_turn.py`
- Review: `scripts/run_take.py`
- Review: `storylab/rag_lab/models.py`

- [ ] **Step 1: Search for removed inference helpers**

Run:

```powershell
rg "_instruction_actor_id|_first_source|first_source|_first_supporting_source" storylab scripts tests
```

Expected:

- No `_instruction_actor_id`.
- No `_first_source` in `storylab/rag_lab/session_service.py`.
- No first-source fallback for instruction actor/corpus ownership.
- Remaining first-source helpers are acceptable only if they support non-ownership metadata and cannot be replaced by `instruction.actor_id` / `instruction.corpus_id`.

- [ ] **Step 2: Search for instruction constructors missing ownership**

Run:

```powershell
rg "ActorRehearsalInstruction\\(" storylab scripts tests -n
```

Expected: every constructor includes `actor_id=` and `corpus_id=`. The only constructor missing those fields is the validation test that proves missing owner fields are rejected.

- [ ] **Step 3: Run focused test suite**

Run:

```powershell
pytest tests/test_models.py tests/test_rehearsal.py tests/test_session_service.py tests/test_run_actor_turn.py tests/test_run_take.py tests/test_actor_service.py tests/test_take_manager.py tests/test_producer_agent.py -q
```

Expected: all selected tests pass.

- [ ] **Step 4: Run normal verification**

Run:

```powershell
pytest -q
ruff check .
pyright
```

Expected: all commands pass.

- [ ] **Step 5: Commit verification cleanup if needed**

If Step 1 or Step 2 found cleanup changes, commit them:

```powershell
git add storylab scripts tests
git commit -m "Clean up rehearsal instruction ownership migration"
```

If there were no cleanup changes, do not create an empty commit.

---

## Self-Review

- Spec coverage: The plan adds direct `actor_id` and `corpus_id` ownership, intentionally rejects old saves without those fields, removes the session-service first-source inference, and updates generation/load/save call sites.
- Placeholder scan: No placeholder steps remain. Each implementation step names concrete files, code changes, commands, and expected outcomes.
- Type consistency: The plan consistently uses `ActorRehearsalInstruction.actor_id`, `ActorRehearsalInstruction.corpus_id`, and existing `SourceReference.actor_id` / `SourceReference.corpus_id`.
