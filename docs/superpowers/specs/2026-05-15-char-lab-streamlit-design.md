# Char Lab Streamlit Design

## Summary

Add a lightweight Streamlit app for interactive character rehearsal and take
generation on top of the existing StoryLab RAG Lab services.

The app is named `char_lab_streamlit` and lives in its own directory. It is a
thin UI shell over the existing runtime session, rehearsal, take, and
ProducerAgent code. It does not replace `scripts/run_experiment.py`, does not
add session persistence, and does not introduce save/load behavior.

## Goals

- Provide a small UI for two characters, a scene description, resulting
  dialogue, and ProducerAgent interaction.
- Keep the active session in Streamlit memory only.
- Use ProducerAgent as the primary control surface for actions such as starting
  rehearsal and running takes.
- Make ProducerAgent action results understandable to the user after each tool
  action.
- Keep setup edits explicit by locking actor and scene fields by default.
- Keep UI code split across small modules instead of one large Streamlit file.

## Non-Goals

- No persisted UI sessions.
- No save/load session UI.
- No database.
- No replacement for the approved experiment runner.
- No new Session / Take / Director lifecycle beyond existing runtime services.
- No actor tools, item inventory, ownership, or location logic.
- No automatic mutation of an active ProducerAgent conversation when setup
  fields change.

## Directory Structure

Create a new package-style directory:

```text
char_lab_streamlit/
  __init__.py
  app.py
  components.py
  constants.py
  session_builder.py
  state.py
```

Responsibilities:

- `app.py`: Streamlit entrypoint, page layout, top-level orchestration.
- `components.py`: setup fields, dialogue view, and producer chat rendering.
- `constants.py`: hardcoded model dropdown options.
- `session_builder.py`: convert UI setup values into `CoreSession`.
- `state.py`: Streamlit session-state keys, initialization, lock/reset helpers.

Add `streamlit` to `requirements.txt`.

## UI Layout

The app has three principal areas.

### Setup

The setup section contains two fixed character positions.

Each character has:

- character name
- based on character
- corpus id dropdown
- LLM model dropdown

Corpus options come from `CorpusRegistry.list_infos()`. The visible label may
include title and corpus id, but the stored value is `corpus_id`.

Model options are hardcoded in `char_lab_streamlit/constants.py`. The default
model should match `settings.actor_turn.model` when it appears in the list;
otherwise use the first configured option.

The setup section also contains:

- scene description textarea
- max turns numeric input

### Dialogue Window

The dialogue window renders `session.latest_take_result.recent_dialogue`.

For each entry, show:

- dialogue number
- character name
- action, if present
- line

The dialogue window reads from session state only. ProducerAgent chat messages
must not be used as the source of actor dialogue.

When no take exists, show a short empty-state message.

### ProducerAgent Chat

The ProducerAgent chat window appears underneath the dialogue window.

The user sends natural-language control messages such as:

- "start rehearsal"
- "run a six-turn take with more pressure"
- "try again, quieter"

The app passes the message to `ProducerAgent.invoke()` and displays the returned
assistant message.

If the agent calls a tool, the displayed message should explain the completed
action after it happens. It must remain a control-plane explanation and must not
copy actor dialogue into ProducerAgent memory.

The ProducerAgent chat should also display live tool status messages from
`ProducerToolEvent` callbacks. When invoking the agent, pass a runtime
`event_sink` to `ProducerAgent.invoke(...)` and append each event to the chat UI
as a control/status message. Render the event `message` and visually
distinguish `started`, `completed`, and `error` phases. Event `args` may be
used for compact debug details, but should not be shown as raw JSON by
default.

## Locking Behavior

Setup fields are locked by default.

### Unlock Setup

An `Unlock setup` button switches the app into setup editing mode.

In setup editing mode:

- actor and scene fields are editable
- ProducerAgent chat input is disabled
- dialogue display remains visible but read-only
- the active runtime session is treated as stale until setup is locked again

This avoids silently changing the context underneath an active ProducerAgent
conversation.

### Lock Setup And Reset Session

A `Lock setup and reset session` button validates the edited setup and creates a
fresh in-memory runtime session.

On success:

- build a new `CoreSession`
- build a new `SessionService`
- build a new `ProducerAgent`
- clear ProducerAgent chat UI history
- clear latest dialogue and take result
- lock setup fields again

The reset is intentional and visible. Changing actors or scene always starts a
new UI runtime session.

## Runtime Session Construction

`session_builder.py` builds a `CoreSession` from current setup values.

Use two stable actor ids:

```text
actor_1
actor_2
```

Each actor maps to `ActorConfig`:

- `actor_id`
- `character_name`
- `based_on_character`
- `source_corpus_id`
- `llm_settings` with the selected actor model

The scene maps to `Scene`:

- `scene_id`: a stable value such as `char-lab-scene`
- `description`: the scene description textarea value

The session maps to `CoreSession`:

- `session_id`: a stable value such as `char-lab-runtime-session`
- `scene`
- two actors
- `default_max_turns`
- `rehearsal_top_k` from settings

The app does not write this session to disk.

## ProducerAgent Integration

The app owns the active `CoreSession`, `SessionService`, and `ProducerAgent` in
Streamlit session state.

Normal flow:

```text
user chat message
  -> ProducerAgent.invoke(message, event_sink=sink)
  -> sink receives ProducerToolEvent status messages
  -> ProducerAgentResult
  -> update active session from result.session
  -> append assistant control message to UI chat history
  -> rerender dialogue from session.latest_take_result
```

ProducerAgent remains responsible for choosing whether to call exactly one
approved tool. The UI does not directly run rehearsal or takes through separate
action buttons in the first version.

`ProducerAgentResult.tool_events` should be retained in UI state for the
completed chat turn so the visible chat transcript can show what tool was run,
when it started, whether it completed, and any tool error. These events are
control-plane messages only. They must not include actor dialogue or retrieved
source fragments.

## Error Handling

Setup validation should fail before resetting the session when:

- either character name is empty
- either based-on character is empty
- either corpus id is empty
- scene description is empty
- max turns is less than one

When ProducerAgent returns `tool_error`, display the error in the chat window and
keep the previous session state.

If no corpora are registered, show a clear setup message and disable session
reset until at least one corpus exists.

If ProducerAgent cannot be created because model settings or API keys are
missing, keep setup available and show the failure in the chat area.

## Testing

Add focused tests for non-Streamlit logic where practical:

- `session_builder.py` creates two actors with stable actor ids.
- selected model ids become actor-specific `LLMSettings`.
- selected corpus ids are preserved per actor.
- scene description becomes `Scene.description`.
- invalid setup values are rejected before session reset.

If ProducerAgent explanation behavior changes, update existing
`tests/test_producer_agent.py` to verify:

- tool summaries remain control-plane text
- actor dialogue is not stored in ProducerAgent chat history
- tool action messages are understandable enough for UI display

Manual verification for the UI:

```powershell
streamlit run char_lab_streamlit/app.py
```

Then verify:

- setup starts locked
- unlocking disables ProducerAgent chat
- locking setup resets dialogue and chat
- corpus dropdown is populated from registered corpora
- ProducerAgent chat appears underneath the dialogue window
- ProducerToolEvent callback messages appear in the ProducerAgent chat window
  while tools run
- running a take updates only the dialogue window with actor dialogue

## Implementation Order

1. Add `streamlit` to `requirements.txt`.
2. Add `char_lab_streamlit/constants.py`.
3. Add `char_lab_streamlit/session_builder.py` with tests.
4. Add `char_lab_streamlit/state.py`.
5. Add `char_lab_streamlit/components.py`.
6. Add `char_lab_streamlit/app.py`.
7. Adjust ProducerAgent result wording only if the current tool summaries are
   too terse for the UI.
8. Run `pytest -q`, `ruff check .`, and `pyright`.

## Runtime Rendering Plan

### Problem

`ProducerAgent._emit_started_event(...)` fires before tool work begins, but the
UI still does not reliably show the started event as a distinct visible phase.

The backend event ordering is already correct. The failure is in how Streamlit
delivers and repaints runtime updates:

- `ProducerAgent.invoke(...)` runs in a background thread
- the thread pushes started/ended/turn/result items into a queue
- the current app uses a polling fragment only to trigger `st.rerun()`
- the actual dialogue/chat/session panes are still owned by the full app run
- Streamlit can collapse `thinking -> started -> ended` before the browser
  paints a stable intermediate frame

### Chosen Fix

Keep the current `ProducerAgent` event sink API and background queue. Change the
Streamlit rendering model instead of adding more backend event work.

Make a timed Streamlit fragment own the runtime panes directly:

- Dialogue
- ProducerAgent chat
- right-side Session panel

That fragment should:

1. call `_apply_runtime_updates(session_state)` once per tick
2. apply at most one queued item per tick
3. render the panes inside the fragment itself

Do not use the fragment only as a poller that triggers whole-app reruns. The
fragment must own the visible runtime surfaces so `tool_started` gets its own
painted frame before later events arrive.

### Expected Result

When the user sends a take or rehearsal command:

1. the app shows `Thinking...`
2. once `ProducerAgent` enters the tool body, the started event reaches the
   queue
3. the runtime fragment applies only that one started event
4. the chat visibly switches from `Thinking...` to the started tool status
5. later ticks apply actor turns, ended event, and final assistant summary

This does not reduce model latency before the tool call exists. It fixes the
rendering path so real started events become visible once emitted.
