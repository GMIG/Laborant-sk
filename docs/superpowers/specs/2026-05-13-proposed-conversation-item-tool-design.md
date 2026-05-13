# Proposed Conversation Item Tool Design

## Goal

Add a lightweight take-time conversation-item proposal path for actor turns.

An actor can receive the latest proposed conversation item, optionally propose a new one through a LangChain tool call, and still produce `ACTION` / `LINE` in the same turn. The latest non-empty proposal becomes mutable take state for later turns.

## Scope

Include:

- `storylab/rag_lab/models.py`
- `storylab/rag_lab/actor_service.py`
- `storylab/rag_lab/take_manager.py`
- `scripts/run_actor_turn.py`
- `scripts/run_take.py`
- `scripts/run_preset_rehearsal_and_take.py`
- related tests
- `prompts/take_actor_prompt.md`

Exclude:

- `scripts/run_rag_lab.py`

## Data Model

Add a minimal take-state model for mutable values owned by a disposable take:

```python
class TakeState(BaseModel):
    latest_proposed_conversation_item: str = ""
```

Extend `ActorTurn`:

```python
class ActorTurn(BaseModel):
    raw_reply: str
    action: str
    line: str
    proposed_conversation_item: str = ""
```

Extend `RecentDialogueEntry`:

```python
class RecentDialogueEntry(BaseModel):
    dialogue_number: int
    actor_id: str
    character_name: str
    turn: ActorTurn
    proposed_conversation_item: str = ""
```

`Scene` remains unchanged. `Scene.initial_conversation_item` is stable user-authored setup. `TakeState.latest_proposed_conversation_item` is disposable take state.

## Actor Service Flow

`ActorService.generate_turn` keeps returning `ActorTurn`.

Add an optional parameter:

```python
proposed_conversation_item: str = ""
```

The actor human prompt includes:

```text
proposed_conversation_item:
{proposed_conversation_item}
```

Bind one tool to the chat model:

```text
propose_conversation_item
```

The tool accepts one string argument:

```text
proposed_conversation_item
```

If the assistant response includes a valid tool call and valid `ACTION` / `LINE`, parse the actor turn normally and store the proposed item on `ActorTurn.proposed_conversation_item`.

If no tool call is present, the field remains `""`.

If multiple tool calls are present, use the first valid `propose_conversation_item` call and ignore the rest. The prompt should instruct the model to call the tool at most once.

## Take Manager Flow

`TakeManager.run_take` creates a local `TakeState`.

For each turn:

1. Pass `take_state.latest_proposed_conversation_item` to `ActorService.generate_turn`.
2. Append the returned `ActorTurn` to `TakeResult.turns`.
3. Append a `RecentDialogueEntry` that copies `turn.proposed_conversation_item`.
4. If `turn.proposed_conversation_item` is non-empty, update `take_state.latest_proposed_conversation_item`.

This keeps mutable take state out of `Scene` while preserving per-turn proposal history in `recent_dialogue`.

## Run JSON Behavior

`scripts/run_take.py` and `scripts/run_preset_rehearsal_and_take.py` continue to save nested `take_result` payloads. Proposal data is included through:

- `take_result.turns[*].proposed_conversation_item`
- `take_result.recent_dialogue[*].proposed_conversation_item`
- `take_result.recent_dialogue[*].turn.proposed_conversation_item`

No top-level duplicate field is added.

`scripts/run_actor_turn.py` adds optional input:

```text
--proposed-conversation-item
```

Its detailed JSON output records:

```json
{
  "actor_turn_info": {
    "input": {
      "proposed_conversation_item": ""
    }
  },
  "actor_turn": {
    "proposed_conversation_item": ""
  }
}
```

## Prompt Updates

Update `prompts/take_actor_prompt.md` to clarify:

- `proposed_conversation_item` is the latest proposal from a previous actor turn, or empty.
- The item is dramatic pressure only, not inventory, ownership, or location state.
- If the supplied item fits the character and moment, use it without calling a tool.
- If redirecting the item, call `propose_conversation_item` at most once.
- If calling the tool, still output `ACTION` and `LINE` in the same response.
- Fix `Othewise` to `Otherwise`.

## Tests

Add or update focused tests for:

- `ActorTurn` defaults `proposed_conversation_item` to `""`.
- `RecentDialogueEntry` defaults `proposed_conversation_item` to `""`.
- `ActorService` sends `proposed_conversation_item:` in the human prompt.
- `ActorService` binds `propose_conversation_item`.
- `ActorService` extracts a tool-call proposal while still parsing `ACTION` / `LINE`.
- No-tool actor output still returns an empty proposal.
- `TakeManager` passes the latest non-empty proposal into later turns.
- `TakeManager` stores each turn proposal in `RecentDialogueEntry`.
- `run_actor_turn.py` logs input and output proposal fields.
- `run_take.py` and `run_preset_rehearsal_and_take.py` include proposal fields through nested `take_result`.

## Non-Goals

- Do not mutate `Scene`.
- Do not add inventory, ownership, location, or actor item-use behavior.
- Do not touch `scripts/run_rag_lab.py`.
- Do not add a broader take-state framework beyond `latest_proposed_conversation_item`.
