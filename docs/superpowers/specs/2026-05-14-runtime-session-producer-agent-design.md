# Runtime Session And ProducerAgent Design

## Summary

Add a runtime-only session system for StoryLab RAG Lab and a separate
LangChain-based ProducerAgent that can operate on the current session through a
small tool surface.

The session is not persisted. It exists only in memory during the process. The
durable artifacts remain explicit saves:

- rehearsal saves in the existing `runs/rehearsal_post_read` compatible format
- take saves in the existing `runs/take` compatible format

This design does not add `SessionRecord`, a database, prompt snapshots, director
evaluation, or accepted-dialogue memory.

## Goals

- Create a small runtime `CoreSession` object that holds the active scene,
  actors, rehearsal instructions, and latest take result.
- Add a deterministic `SessionService` that owns session operations.
- Add a separate `ProducerAgent` LangChain agent that routes user requests to
  three tools only: `start_rehearsal`, `run_take`, and `save_take_results`.
- Support a future Perspective UI chat surface that sends user control messages
  to ProducerAgent and receives structured results for display.
- Keep rehearsal save/load functions available on `SessionService` for CLI,
  setup, and future UI use, without exposing them to ProducerAgent.
- Pass per-take director instruction explicitly into take generation.
- Keep ProducerAgent conversation memory separate from actor dialogue.

## Non-Goals

- No persisted sessions.
- No `SessionRecord`.
- No SQLite or other database.
- No full Session / Take / Director lifecycle implementation.
- No actor session memory writes.
- No director evaluation.
- No prompt snapshots.
- No changes to `preset/sample_rehearsal_and_take.json`.

## Data Model

Add `CoreSession` and `SessionStatus` to `storylab/rag_lab/models.py`.

```python
SessionStatus = Literal["draft", "ready", "take_completed"]

class CoreSession(BaseModel):
    session_id: str
    status: SessionStatus = "draft"

    scene: Scene
    actors: list[ActorConfig]
    director: DirectorConfig | None = None

    default_max_turns: int | None = None
    rehearsal_top_k: int | None = None

    rehearsal_instructions: list[ActorRehearsalInstruction] = Field(
        default_factory=list
    )
    rehearsal_save_paths: list[str] = Field(default_factory=list)

    latest_director_instruction: str = ""
    latest_take_result: TakeResult | None = None
    latest_take_save_path: str | None = None

    created_at: str | None = None
    updated_at: str | None = None
```

`CoreSession` is the active runtime aggregate. It should not read or write files
itself.

## Runtime Session Seed JSON

Create a new sample file, for example `preset/sample_runtime_session.json`. Do
not modify `preset/sample_rehearsal_and_take.json`.

The new sample uses existing domain object field names directly:

```json
{
  "session_id": "room-clearout-runtime-session",
  "scene": {
    "scene_id": "room",
    "description": "Two people must clear out someone else's room after the owner's death. Papa Molo wants to preserve the belongings. Fekla must empty the room by evening."
  },
  "actors": [
    {
      "actor_id": "fekla",
      "character_name": "Fekla",
      "based_on_character": "Olenka",
      "source_corpus_id": "chekhov-darling-openai"
    },
    {
      "actor_id": "papa",
      "character_name": "Papa Molo",
      "based_on_character": "Sherlock Holmes",
      "source_corpus_id": "doyle-ethude-part1-openai"
    }
  ],
  "default_max_turns": 10,
  "rehearsal_top_k": 3
}
```

`SessionService.create_from_json_file()` loads this shape into a draft
`CoreSession`. It does not run rehearsal.

## SessionService

Add `storylab/rag_lab/session_service.py`.

`SessionService` is the deterministic application boundary used by scripts,
future UI code, and ProducerAgent.

```python
class SessionService:
    def create_from_json_file(self, path: Path | str) -> CoreSession: ...

    def start_rehearsal(self, session: CoreSession) -> CoreSession: ...
    def save_rehearsal(self, session: CoreSession) -> CoreSession: ...
    def load_rehearsal(
        self,
        paths: list[Path | str],
        session: CoreSession | None = None,
    ) -> CoreSession: ...

    def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
    ) -> CoreSession: ...

    def save_take_results(self, session: CoreSession) -> CoreSession: ...
```

### create_from_json_file

- Reads JSON from disk.
- Validates directly into `CoreSession`.
- Forces `status` to `draft`.
- Requires a scene and at least one actor.
- Fills `created_at` and `updated_at` on the returned session if absent.
- Does not call any LLM.

### start_rehearsal

- Runs rehearsal for all actors in the current session.
- Uses `session.rehearsal_top_k` when present.
- Replaces `session.rehearsal_instructions`.
- Clears `latest_take_result`, `latest_director_instruction`, and
  `latest_take_save_path`.
- Sets `status` to `ready`.
- Does not save rehearsal files.

### save_rehearsal

- Requires one rehearsal instruction per actor.
- Writes one existing `rehearsal_post_read` compatible save per actor.
- Updates `session.rehearsal_save_paths`.
- Does not change session status.

The user-facing term is "save". The existing `save_experiment_log()` helper may
still be reused as the implementation detail.

### load_rehearsal

- Reads existing `rehearsal_post_read` compatible saves.
- Creates scene, actors, and rehearsal instructions from those saves.
- If a session is provided, replaces its scene, actors, and instructions.
- Sets `status` to `ready`.
- Clears latest take state.
- Updates `rehearsal_save_paths`.

### run_take

- Requires valid rehearsal instructions for the session actors.
- Uses explicit `max_turns`, otherwise `session.default_max_turns`.
- Requires `max_turns > 0`.
- Passes `director_instruction` explicitly through `TakeManager` and
  `ActorService`.
- Stores the result in `latest_take_result`.
- Stores the instruction in `latest_director_instruction`.
- Sets `status` to `take_completed`.

### save_take_results

- Requires `latest_take_result`.
- Writes an existing `runs/take` compatible save.
- Includes `session_id`, scene, actors, director instruction, max turns, and the
  take result.
- Updates `latest_take_save_path`.
- Does not persist the session itself.

## Take Direction

Add `director_instruction` as explicit per-take input.

```python
TakeManager.run_take(..., director_instruction: str = "")
ActorService.generate_turn(..., director_instruction: str = "")
```

The actor prompt human input gets a separate section:

```text
take_director_instruction:
<director instruction>
```

Do not merge this text into rehearsal instructions. Rehearsal instructions are
source-derived guidance; director instruction is disposable per-take pressure.

## ProducerAgent

Add `storylab/rag_lab/producer_agent.py`.

ProducerAgent is a LangChain tool-calling agent over an active runtime session.
It should not own session logic directly.
Use LangChain's tool-calling agent pattern with `create_tool_calling_agent` and
`AgentExecutor`; do not implement a custom agent loop for the first version.

```python
class ProducerAgent:
    def __init__(
        self,
        session: CoreSession,
        session_service: SessionService,
        settings: Settings | None = None,
        prompt_path: Path | str | None = None,
    ) -> None:
        ...

    def invoke(self, user_input: str) -> ProducerAgentResult:
        ...
```

The active `CoreSession` is provided by the caller. ProducerAgent does not
create, discover, or persist sessions. A CLI, script, or Perspective UI prepares
the runtime session and passes it into ProducerAgent.

```python
session_service = SessionService()
session = session_service.create_from_json_file("preset/sample_runtime_session.json")
producer_agent = ProducerAgent(session=session, session_service=session_service)
```

ProducerAgent exposes only three tools:

- `start_rehearsal`
- `run_take`
- `save_take_results`

`save_rehearsal` and `load_rehearsal` remain `SessionService` functions for CLI,
setup, tests, and future UI workflows.

### Tool Behavior

`start_rehearsal` takes no arguments. It calls
`SessionService.start_rehearsal()` and returns a short summary.

`run_take` accepts:

- `director_instruction: str`
- `max_turns: int | None`

It calls `SessionService.run_take()` and returns a short summary.

`save_take_results` takes no arguments. It calls
`SessionService.save_take_results()` and returns the saved path summary.

Tool functions should update the held runtime `CoreSession` and return concise
control-plane messages. They should not return actor dialogue or retrieved source
fragments.

### LangChain Construction

ProducerAgent should build a normal LangChain tool-calling agent executor:

```python
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)

agent = create_tool_calling_agent(
    llm=chat_model,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    return_intermediate_steps=True,
    max_iterations=2,
)
```

`max_iterations=2` gives the agent one tool call and one final response. After
execution, ProducerAgent should inspect intermediate steps and reject or report
an error if more than one tool was called.

## Perspective UI Chat Boundary

Perspective UI is a caller of ProducerAgent, not a replacement for it. The UI
owns the active runtime objects and passes user chat text to the agent:

```text
Perspective UI
  -> active CoreSession
  -> ProducerAgent.invoke(user_message)
  -> ProducerAgentResult
  -> render assistant message and session status
```

Add a small result model for UI and tests:

```python
class ProducerAgentResult(BaseModel):
    message: str
    session: CoreSession
    tool_name: str | None = None
    tool_error: str | None = None
```

The UI should use `ProducerAgentResult.session` as the updated runtime session
after each chat turn. It can render saved paths, status, and high-level take
metadata from the session, but it should not receive actor dialogue through
ProducerAgent chat history.

ProducerAgent should expose a simple synchronous chat method first:

```python
def invoke(self, user_input: str) -> ProducerAgentResult: ...
```

Streaming can be added later for Perspective UI, but it is out of scope for the
first implementation.

## ProducerAgent Memory

Use LangChain `InMemoryChatMessageHistory` for human-to-ProducerAgent control
conversation only.

Store examples:

- Human: "run 6 turns with more emotion"
- ProducerAgent: "Generated a 6-turn take with director instruction: more
  emotion."
- Human: "save this"
- ProducerAgent: "Saved latest take to runs/take/..."

Do not store:

- actor `ACTION` / `LINE` output
- `TakeResult.recent_dialogue`
- retrieved source fragments
- rehearsal instructions

Actor dialogue remains in `TakeResult` and take saves only.

## Prompt Rules

Update `prompts/producer_agent_prompt.md` to list only the three ProducerAgent
tools.

The prompt should also state:

- Conversation memory contains only the control conversation between the user and
  ProducerAgent.
- Do not store, replay, summarize, or treat generated actor dialogue as
  ProducerAgent conversation memory.
- Use session state to know whether a latest take exists.
- Do not copy take dialogue into ProducerAgent memory.

## Testing

Add `tests/test_session_service.py` for:

- creating a draft session from runtime seed JSON
- forcing seed-loaded sessions to `draft`
- rejecting missing scene or empty actor lists
- running rehearsal for all actors
- replacing old rehearsal instructions on repeated `start_rehearsal`
- clearing latest take state when rehearsal restarts
- saving one rehearsal save per actor
- loading a ready session from rehearsal saves
- running a take with explicit director instruction
- saving a take in existing `runs/take` compatible shape

Update take/actor tests for:

- `TakeManager.run_take()` passes `director_instruction` to `ActorService`
- `ActorService.generate_turn()` includes `take_director_instruction` as a
  separate prompt input section

Add ProducerAgent tests with fake chat/tool behavior for:

- tool surface contains only `start_rehearsal`, `run_take`, and
  `save_take_results`
- ProducerAgent chat history stores control summaries only
- actor dialogue is not added to ProducerAgent chat history

## Implementation Order

1. Add `CoreSession` and runtime session seed sample.
2. Add `SessionService` with fakeable collaborators.
3. Add director instruction pass-through to `TakeManager` and `ActorService`.
4. Add rehearsal save/load support.
5. Add take save support.
6. Update ProducerAgent prompt.
7. Add `ProducerAgent`.

Scripts can be migrated to `SessionService` later. The first implementation
should keep existing scripts working.
