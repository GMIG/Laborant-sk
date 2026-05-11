# Lightweight TakeManager Design

## Context

StoryLab currently has a focused RAG Lab implementation. The codebase has
`ActorService.generate_turn(actor, instruction)`, `ActorConfig`,
`ActorRehearsalInstruction`, `ActorTurn`, and `Scene` models. The actor prompt
already accepts `scene_state` and `recent_dialogue`, but `ActorService` always
sends empty strings for both.

The UML and README describe larger future Take, Session, Director, and tool
systems. For this milestone they are reference material only. This design adds
only a lightweight dispatcher for multi-actor turn generation.

## Goal

Add a minimal `TakeManager` with a `run_take` method. It should run a bounded
round-robin sequence of actor turns, pass accumulated dialogue back into each
subsequent actor prompt, and return the generated turns plus the final
`recent_dialogue` string.

This does not implement full take lifecycle, director planning, prompt
snapshots, persistence, tool calls, acceptance/restart, or session memory.

## Public Shape

Add `storylab/rag_lab/take_manager.py` with:

```python
class TakeManager:
    def __init__(self, actor_service: ActorService | None = None) -> None: ...

    def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
    ) -> TakeResult: ...
```

Add a small `TakeResult` model in `storylab/rag_lab/models.py`:

```python
class TakeResult(BaseModel):
    scene_id: str
    max_turns: int
    turns: list[ActorTurn]
    recent_dialogue: str
```

Do not add a separate `ActorTurnInput` model.

## ActorService Change

Keep the existing direct method shape, but allow the dispatcher to pass runtime
scene and dialogue context:

```python
def generate_turn(
    self,
    actor: ActorConfig,
    instruction: ActorRehearsalInstruction,
    scene: Scene | None = None,
    recent_dialogue: str = "",
) -> ActorTurn:
```

`scene_state` should be formatted from the provided `Scene`. A compact
human-readable form is enough, using existing scene fields such as description,
stage description, surroundings, premise, initial conversation item, and
constraints. If no scene is provided, preserve the current empty `scene_state`
behavior.

## Dispatch Rules

`run_take` validates:

- `actors` is not empty.
- `max_turns` is greater than zero.
- `instructions` has the same length as `actors`.

Instructions are matched to actors by list position. This avoids changing
`ActorRehearsalInstruction`, which currently does not have a direct `actor_id`.

The manager loops from turn `0` to `max_turns - 1`:

1. Select actor index `turn_index % len(actors)`.
2. Call `ActorService.generate_turn(actor, instruction, scene, recent_dialogue)`.
3. Store the returned `ActorTurn`.
4. Append a readable dialogue line to `recent_dialogue`.

The dialogue line format should be stable and simple:

```text
Actor Name: spoken line
```

If the generated line is `[silence]`, still append it. Actions remain available
on each `ActorTurn`, but `recent_dialogue` only needs the spoken line for this
first dispatcher.

## Testing

Add focused tests for:

- `TakeManager.run_take` alternates actors round-robin up to `max_turns`.
- Each generated call receives the accumulated `recent_dialogue` from prior
  turns.
- `TakeResult.recent_dialogue` includes every generated line in order.
- Validation rejects empty actors, non-positive `max_turns`, and mismatched
  actor/instruction lengths.
- `ActorService.generate_turn` sends non-empty `scene_state` and supplied
  `recent_dialogue` when provided, while preserving current behavior when they
  are omitted.

## Non-Goals

- No Session or Director module.
- No persistent Take model.
- No take ids, turn ids, prompt snapshots, or saved logs.
- No tool dispatch.
- No actor session memory writes.
- No generated dialogue in corpus storage.
