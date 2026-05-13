# Proposed Conversation Item Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight LangChain tool path that lets actors propose a take-time conversation item while still returning an actor `ACTION` / `LINE`.

**Architecture:** Keep stable scene setup on `Scene` and mutable take-time state on a new minimal `TakeState`. Store proposed items on `ActorTurn` and copy them into `RecentDialogueEntry`, so run JSON output is naturally nested under existing result objects.

**Tech Stack:** Python, Pydantic v2, LangChain `ChatOpenAI.bind_tools`, pytest, ruff, pyright.

---

### Task 1: Add Model Fields

**Files:**
- Modify: `storylab/rag_lab/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing model tests**

Add `tests/test_models.py`:

```python
from __future__ import annotations

from storylab.rag_lab.models import ActorTurn, RecentDialogueEntry, TakeState


def test_actor_turn_defaults_proposed_conversation_item_to_empty_string():
    turn = ActorTurn(
        raw_reply="ACTION: [none]\nLINE: [silence]",
        action="[none]",
        line="[silence]",
    )

    assert turn.proposed_conversation_item == ""
    assert turn.model_dump(mode="json")["proposed_conversation_item"] == ""


def test_recent_dialogue_entry_defaults_proposed_conversation_item_to_empty_string():
    entry = RecentDialogueEntry(
        dialogue_number=1,
        actor_id="actor-fekla",
        character_name="Fekla",
        turn=ActorTurn(
            raw_reply="ACTION: [none]\nLINE: [silence]",
            action="[none]",
            line="[silence]",
        ),
    )

    assert entry.proposed_conversation_item == ""
    assert entry.model_dump(mode="json")["proposed_conversation_item"] == ""


def test_take_state_tracks_latest_proposed_conversation_item():
    state = TakeState()

    assert state.latest_proposed_conversation_item == ""
    assert state.model_dump(mode="json") == {
        "latest_proposed_conversation_item": ""
    }
```

- [ ] **Step 2: Run model tests to verify RED**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_models.py`

Expected: fail because `TakeState` and proposal fields do not exist.

- [ ] **Step 3: Implement minimal model fields**

In `storylab/rag_lab/models.py`, add:

```python
class ActorTurn(BaseModel):
    raw_reply: str
    action: str
    line: str
    proposed_conversation_item: str = ""
```

Add the field to `RecentDialogueEntry`:

```python
proposed_conversation_item: str = ""
```

Add before `TakeResult`:

```python
class TakeState(BaseModel):
    latest_proposed_conversation_item: str = ""
```

- [ ] **Step 4: Run model tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_models.py`

Expected: pass.

### Task 2: Add ActorService Tool Input and Extraction

**Files:**
- Modify: `storylab/rag_lab/actor_service.py`
- Modify: `tests/test_actor_service.py`

- [ ] **Step 1: Write failing ActorService tests**

Update fake chat classes in `tests/test_actor_service.py` so tests that call `generate_turn` define:

```python
def bind_tools(self, tools: object) -> object:
    captured["tools"] = tools
    return self
```

Add focused tests:

```python
def test_actor_service_sends_proposed_conversation_item_and_binds_tool(
    tmp_path, monkeypatch
):
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

        def bind_tools(self, tools: object) -> object:
            captured["tools"] = tools
            return self

        def invoke(self, messages: object) -> object:
            captured["messages"] = messages

            class Response:
                content = "ACTION: [none]\nLINE: Say it."
                tool_calls: list[dict[str, Any]] = []

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(
        _actor(),
        _instruction(),
        proposed_conversation_item="the old photograph",
    )

    messages = cast(list[Any], captured["messages"])
    assert "proposed_conversation_item:" in messages[1].content
    assert "the old photograph" in messages[1].content
    assert "propose_conversation_item" in str(captured["tools"])
    assert turn.proposed_conversation_item == ""
```

```python
def test_actor_service_extracts_proposed_conversation_item_tool_call(
    tmp_path, monkeypatch
):
    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def bind_tools(self, tools: object) -> object:
            return self

        def invoke(self, messages: object) -> object:
            class Response:
                content = "ACTION: lifts the photograph\nLINE: Look at this."
                tool_calls = [
                    {
                        "name": "propose_conversation_item",
                        "args": {
                            "proposed_conversation_item": "the old photograph"
                        },
                    }
                ]

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    service = ActorService(
        settings=_settings(tmp_path),
        prompt_path=_prompt_path(tmp_path),
    )

    turn = service.generate_turn(_actor(), _instruction())

    assert turn.action == "lifts the photograph"
    assert turn.line == "Look at this."
    assert turn.proposed_conversation_item == "the old photograph"
```

- [ ] **Step 2: Run ActorService tests to verify RED**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_actor_service.py`

Expected: fail because `proposed_conversation_item` is not accepted and the tool is not bound/extracted.

- [ ] **Step 3: Implement minimal ActorService support**

In `storylab/rag_lab/actor_service.py`:

- Add `proposed_conversation_item` to `_actor_human_input`.
- Add parameter `proposed_conversation_item: str = ""` to `generate_turn`.
- Pass it to `prompt.format_messages`.
- Define `propose_conversation_item` as a LangChain tool.
- Call `chat.bind_tools([propose_conversation_item])` before `invoke`.
- Extract the first valid `propose_conversation_item` value from `response.tool_calls`.
- Pass the value to `_parse_actor_turn(raw_reply, proposed_conversation_item=...)`.

- [ ] **Step 4: Run ActorService tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_actor_service.py`

Expected: pass.

### Task 3: Wire TakeState Through TakeManager

**Files:**
- Modify: `storylab/rag_lab/take_manager.py`
- Modify: `tests/test_take_manager.py`

- [ ] **Step 1: Write failing TakeManager tests**

Update the fake service call capture to include `proposed_conversation_item`.

Add expectations that:

- First actor receives `""`.
- After an actor returns `ActorTurn(..., proposed_conversation_item="the photograph")`, the next actor receives `"the photograph"`.
- `RecentDialogueEntry.proposed_conversation_item` copies the proposal from the turn.

- [ ] **Step 2: Run TakeManager tests to verify RED**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_take_manager.py`

Expected: fail because `TakeManager` does not pass or store proposed items.

- [ ] **Step 3: Implement TakeManager state updates**

In `storylab/rag_lab/take_manager.py`:

- Import `TakeState`.
- Create `take_state = TakeState()`.
- Pass `proposed_conversation_item=take_state.latest_proposed_conversation_item` to `generate_turn`.
- Set `RecentDialogueEntry(proposed_conversation_item=turn.proposed_conversation_item)`.
- Update `take_state.latest_proposed_conversation_item` when the returned value is non-empty after stripping.

- [ ] **Step 4: Run TakeManager tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_take_manager.py`

Expected: pass.

### Task 4: Update Run Script JSON Behavior

**Files:**
- Modify: `scripts/run_actor_turn.py`
- Modify: `tests/test_run_actor_turn.py`
- Modify: `tests/test_run_take.py`
- Modify: `tests/test_run_preset_rehearsal_and_take.py`

- [ ] **Step 1: Write failing run script tests**

In `tests/test_run_actor_turn.py`, assert:

- `build_actor_turn_input_from_cli(..., proposed_conversation_item="the photograph")` stores the input.
- `build_actor_turn_info` includes `"proposed_conversation_item": "the photograph"`.
- `build_actor_turn_experiment` passes the input to `ActorService.generate_turn`.
- output JSON includes `actor_turn.proposed_conversation_item`.

In take and preset tests, assert nested `take_result` entries include `proposed_conversation_item`.

- [ ] **Step 2: Run run-script tests to verify RED**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_run_actor_turn.py tests\test_run_take.py tests\test_run_preset_rehearsal_and_take.py`

Expected: fail because CLI/input plumbing and JSON assertions are not implemented.

- [ ] **Step 3: Implement run script plumbing**

In `scripts/run_actor_turn.py`:

- Add dataclass field `proposed_conversation_item: str = ""` to `ActorTurnInput`.
- Add CLI argument `--proposed-conversation-item`.
- Add function parameters to input builders.
- Include the field in `build_actor_turn_info()["input"]`.
- Pass the field to `service.generate_turn`.

`scripts/run_take.py` and `scripts/run_preset_rehearsal_and_take.py` should not need new output logic because `jsonable` serializes nested Pydantic fields.

- [ ] **Step 4: Run run-script tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m pytest -q tests\test_run_actor_turn.py tests\test_run_take.py tests\test_run_preset_rehearsal_and_take.py`

Expected: pass.

### Task 5: Update Prompt and Full Verification

**Files:**
- Modify: `prompts/take_actor_prompt.md`

- [ ] **Step 1: Update prompt text**

Make the prompt clarify:

- `proposed_conversation_item` is latest previous proposal or empty.
- The item is dramatic pressure only.
- Accept fitting items without a tool call.
- Redirect by calling `propose_conversation_item` at most once.
- Tool call response must still include `ACTION` and `LINE`.
- Fix `Othewise` to `Otherwise`.

- [ ] **Step 2: Run focused tests**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q tests\test_models.py tests\test_actor_service.py tests\test_take_manager.py tests\test_run_actor_turn.py tests\test_run_take.py tests\test_run_preset_rehearsal_and_take.py
```

Expected: pass.

- [ ] **Step 3: Run normal verification**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check .
.venv\Scripts\pyright.exe
```

Expected: all pass.
