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
structured `recent_dialogue` entries.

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

Add small dialogue/result models in `storylab/rag_lab/models.py`:

```python
class RecentDialogueEntry(BaseModel):
    dialogue_number: int
    actor_id: str
    character_name: str
    turn: ActorTurn


class TakeResult(BaseModel):
    scene_id: str
    max_turns: int
    turns: list[ActorTurn]
    recent_dialogue: list[RecentDialogueEntry]
```

Do not add a separate `ActorTurnInput` model.

`RecentDialogueEntry` is the application-level take transcript object. It keeps
dialogue structured instead of treating the transcript as an opaque string. The
dialogue number is one-based and represents the generated turn order inside the
take. The entry stores actor identity beside the full `ActorTurn` rather than
copying individual turn fields.

This keeps the design open for later `ActorTurn` growth. If `ActorTurn` later
adds tool invocations, a next-step recommendation, or "who acts next" status,
the transcript can carry those fields through `turn` without changing the
`TakeResult.recent_dialogue` shape.

## ActorService Change

Keep the existing direct method shape, but allow the dispatcher to pass runtime
scene and dialogue context:

```python
def generate_turn(
    self,
    actor: ActorConfig,
    instruction: ActorRehearsalInstruction,
    scene: Scene | None = None,
    recent_dialogue: list[RecentDialogueEntry] | None = None,
) -> ActorTurn:
```

`scene_state` should be formatted from the provided `Scene`. A compact
human-readable form is enough, using existing scene fields such as description,
stage description, surroundings, premise, initial conversation item, and
constraints. If no scene is provided, preserve the current empty `scene_state`
behavior.

`recent_dialogue` should stay structured until the prompt is assembled.
`ActorService` can format it into prompt text immediately before calling the
model. The formatted text should include each entry's dialogue number, character
name, `turn.action`, and `turn.line` so the actor sees both spoken dialogue and
important physical behavior.

Example prompt formatting:

```text
1. Actor Anna
   ACTION: looks toward the door
   LINE: We should wait.

2. Actor Vronsky
   ACTION: [none]
   LINE: Wait for what?
```

If `recent_dialogue` is omitted or empty, preserve the current empty
`recent_dialogue` prompt behavior.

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
4. Append a `RecentDialogueEntry` to `recent_dialogue`.

Each appended entry should contain:

- `dialogue_number`: `turn_index + 1`.
- `actor_id`: the active actor's `actor_id`.
- `character_name`: the active actor's `character_name`.
- `turn`: the generated `ActorTurn`.

If `turn.line` is `[silence]`, still append it. If `turn.action` is `[none]`,
still append it. This keeps the transcript complete and lets later actors
respond to silence and physical behavior, not only spoken text.

## Testing

Add focused tests for:

- `TakeManager.run_take` alternates actors round-robin up to `max_turns`.
- Each generated call receives the accumulated structured `recent_dialogue`
  entries from prior turns.
- `TakeResult.recent_dialogue` includes every generated entry in order, with
  dialogue number, actor id, character name, and the generated `ActorTurn`.
- `ActorService.generate_turn` formats structured `recent_dialogue` into prompt
  text containing dialogue number, character name, `turn.action`, and
  `turn.line`.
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
