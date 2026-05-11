# Lightweight TakeManager Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a minimal `TakeManager.run_take` dispatcher that alternates actors, preserves structured recent dialogue, and passes scene/dialogue context into actor turn generation.

**Architecture:** Add two small Pydantic transcript/result models in `models.py`, extend `ActorService.generate_turn` with optional scene and structured dialogue inputs, and create `take_manager.py` as a narrow dispatcher over the existing actor service. No session, director, tool, persistence, or prompt snapshot behavior is included.

**Tech Stack:** Python, Pydantic v2, LangChain prompt formatting, pytest.

---

### Task 1: ActorService Runtime Context

**Files:**
- Modify: `tests/test_actor_service.py`
- Modify: `storylab/rag_lab/models.py`
- Modify: `storylab/rag_lab/actor_service.py`

- [x] **Step 1: Write failing tests**

Add tests proving `generate_turn` can receive a `Scene` and structured recent dialogue while preserving existing defaults.

- [x] **Step 2: Run actor service tests and verify failure**

Run: `pytest tests/test_actor_service.py -q`

Expected: tests fail because `RecentDialogueEntry` is missing and `generate_turn` does not accept `scene` or `recent_dialogue`.

- [x] **Step 3: Implement minimal model and ActorService changes**

Add `RecentDialogueEntry` and `TakeResult` to `models.py`. Extend `generate_turn` with optional `scene` and `recent_dialogue`; format scene fields and recent dialogue only when supplied.

- [x] **Step 4: Run actor service tests and verify pass**

Run: `pytest tests/test_actor_service.py -q`

Expected: all actor service tests pass.

### Task 2: TakeManager Dispatcher

**Files:**
- Create: `tests/test_take_manager.py`
- Create: `storylab/rag_lab/take_manager.py`

- [x] **Step 1: Write failing TakeManager tests**

Add tests for round-robin dispatch, accumulated recent dialogue passed into each call, final structured transcript, and validation errors.

- [x] **Step 2: Run TakeManager tests and verify failure**

Run: `pytest tests/test_take_manager.py -q`

Expected: tests fail because `storylab.rag_lab.take_manager` does not exist.

- [x] **Step 3: Implement minimal TakeManager**

Create `TakeManager` with injected `ActorService`, ordered actor/instruction matching, validation, round-robin `max_turns` loop, and `TakeResult` return.

- [x] **Step 4: Run TakeManager tests and verify pass**

Run: `pytest tests/test_take_manager.py -q`

Expected: all TakeManager tests pass.

### Task 3: Regression Verification

**Files:**
- Existing tests and modified files.

- [x] **Step 1: Run focused tests**

Run: `pytest tests/test_actor_service.py tests/test_take_manager.py -q`

Expected: all focused tests pass.

- [x] **Step 2: Run standard verification**

Run: `pytest -q`
Run: `ruff check .`
Run: `pyright`

Expected: all verification commands pass, or any unrelated existing failures are reported with details.
