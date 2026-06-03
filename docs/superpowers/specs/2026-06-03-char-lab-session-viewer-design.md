# Char Lab Session Viewer Design

## Status

Approved design direction for specification and implementation planning.

## Summary

Add a new lightweight technical Streamlit helper named
`char_lab_session_viewer`. It lives beside the existing `char_lab_streamlit`
ProducerAgent UI and does not replace or import that app.

The viewer reflects one active `CoreSession`. It is JSON-first: the session is
shown, edited, applied, loaded, saved, rehearsed, and used for takes through
explicit controls. It has no ProducerAgent dependency and does not infer
runtime actions from user text.

The viewer is also intended to become a reusable helper page. A future main app
should be able to hand it a `CoreSession`, raw session JSON, or a session JSON
file path, then let the user inspect and operate on that session.

## Goals

- Provide a technical UI for inspecting and editing one `CoreSession`.
- Build the session editor from `CoreSession` JSON rather than hard-coded form
  fields.
- Keep JSON editing user friendly enough for repeated technical use, including
  syntax highlighting when a suitable Streamlit editor component is available.
- Support nested session data such as actors, scene, rehearsal results,
  retrieved chunks, latest take result, and LLM settings.
- Load and save session JSON through buttons.
- Support both project-local `runs/sessions/` files and explicit file paths.
- Run rehearsal and take commands directly through runtime services.
- Provide both a full rehearsal command and per-actor rehearsal stage debug
  commands.
- Update the visible UI after every command.
- Render dialogue from `session.latest_take_result.recent_dialogue` in a simple
  clean window.
- Include a settings viewer/editor that can apply page-local settings and write
  sanitized changes back to `settings.json`.
- Keep the page reusable by another Streamlit page or app.

## Non-Goals

- No ProducerAgent dependency.
- No ProducerAgent chat transcript or natural-language command input.
- No backend tool execution inferred from text.
- No actor tools, item inventory, item ownership, or item-location behavior.
- No generated dialogue mixed into the corpus vector store.
- No change to `CoreSession`, rehearsal, take, corpus, or settings semantics
  unless implementation discovers a minimal compatibility helper is needed.
- No broad context manager or heavy context builder.
- No polished end-user onboarding. This is a technical helper.

## Package Layout

Create a separate package:

```text
char_lab_session_viewer/
  __init__.py
  app.py
  session_page.py
  state.py
  handoff.py
  session_io.py
  session_editor.py
  settings_io.py
  settings_panel.py
  commands.py
  components.py
```

Responsibilities:

- `app.py`: standalone Streamlit wrapper for `streamlit run`.
- `session_page.py`: reusable page entrypoint, such as
  `render_session_page`.
- `state.py`: Streamlit state keys, initialization, active session, editor text,
  partial rehearsal artifacts, active settings, and last status/error.
- `handoff.py`: validation boundary for sessions passed by another page.
- `session_io.py`: session file listing, loading, and saving.
- `session_editor.py`: serialize, parse, validate, and apply `CoreSession`
  JSON.
- `settings_io.py`: raw `settings.json` read/write, sanitization, validation,
  and conversion helpers.
- `settings_panel.py`: settings viewer/editor UI.
- `commands.py`: direct runtime command execution.
- `components.py`: visual rendering for command controls, artifact panels,
  session JSON editor, status strip, and dialogue.

Dependency direction:

```text
char_lab_session_viewer -> char_lab
char_lab_streamlit      -> char_lab
scripts                 -> char_lab
char_lab                -> no UI packages
```

The existing `char_lab_streamlit` package remains independent. Shared CSS is not
required for v1.

## Reusable Page API

`session_page.py` should expose a page-level function that another Streamlit
page can call. Suggested API:

```python
def render_session_page(
    *,
    settings: Settings | None = None,
    initial_session: CoreSession | None = None,
    initial_session_json: str | dict[str, object] | None = None,
    initial_session_path: Path | str | None = None,
    state_namespace: str = "char_lab_session_viewer",
) -> CoreSession | None:
    raise NotImplementedError
```

Only one initial session source may be supplied at a time. Handoff inputs are
validated through the same paths as manual load:

- `CoreSession` is copied into page state.
- raw JSON is validated with `CoreSession.model_validate`.
- file paths are loaded through `SessionService.create_from_json_file` when a
  phase-specific load is needed, or through a small helper that validates the
  JSON as `CoreSession`.

The handoff boundary supplies session state only. Runtime operations still
require explicit button clicks.

## Interface

The page has four main areas.

### Top Command Bar

Show compact session status and file controls:

- `New draft session`
- `Load from runs/sessions`
- `Load from path`
- `Save to runs/sessions`
- `Save to path`
- status values:
  - session id
  - status
  - actor count
  - rehearsal result count
  - latest take turn count
  - active settings source/status

### Session JSON Panel

Show one large JSON editor seeded from the active `CoreSession`:

- `Apply session JSON`
- `Reset editor from active session`
- parse and validation errors

The editor is the primary way to see and edit session fields and child fields.
It must not hard-code actor count or session field layout. It serializes and
validates the Pydantic model instead of maintaining separate preset widgets for
actors, scene, rehearsals, or take state.

### Runtime Command Panel

Controls:

- `Run full rehearsal`
- actor selector for stage debug controls
- `Generate pre-read query`
- `Retrieve rehearsal fragments`
- `Generate post-read instruction`
- `Commit actor rehearsal result`
- director instruction textarea
- max turns input
- `Run take`

Full rehearsal calls `SessionService.start_rehearsal`. A successful command
replaces `session.rehearsal_results`, clears latest take state through existing
service behavior, sets the session to ready, refreshes the session JSON editor,
and rerenders artifacts.

Take generation calls `SessionService.run_take`. It updates
`latest_take_result`, `latest_director_instruction`, session status, the JSON
editor, and the dialogue window.

### Rehearsal Artifact Panel

Show selected actor artifacts:

- partial `pre_read_query` held in UI state
- partial `retrieved_chunks` held in UI state
- partial `post_read_instruction` held in UI state
- committed `ActorRehearsalResult` from the active session, if present

Use expandable JSON blocks for technical detail. Keep retrieved fragments
visibly separate from generated rehearsal instructions.

### Dialogue Window

Render only `session.latest_take_result.recent_dialogue`.

Each turn shows:

- dialogue number
- character name
- action, if present
- line

The dialogue window does not read from command logs, settings logs, or any chat
transcript.

## Session Editing

The active session and editor text are separate state values.

`Apply session JSON`:

1. parse editor text as JSON object;
2. validate with `CoreSession.model_validate`;
3. replace the active session with a deep copy of the validated model;
4. clear session validation errors;
5. refresh derived status and artifacts.

`Reset editor from active session` serializes the active session with
`model_dump(mode="json")` and discards unapplied text changes.

When commands mutate the active session, the editor should refresh from the
updated session so the UI always reflects command results.

## JSON Editor UX

Session and settings editors should be comfortable for repeated technical use.
Prefer a syntax-highlighted editable code component when implementation
confirms it works with the current Streamlit version and project dependencies.

Known candidates to evaluate during implementation:

- `streamlit-code-editor`: a React Ace based Streamlit editor component with a
  more recent PyPI release history.
- `streamlit-ace`: an Ace editor component for Streamlit with direct JSON mode
  support, but older release history.

Selection rule:

1. prefer the smallest maintained component that supports editable JSON syntax
   highlighting, stable Streamlit reruns, and returning plain text;
2. add exactly one editor dependency to `requirements.txt` if it is adopted;
3. wrap the dependency behind a local adapter function so the rest of the page
   does not import the component directly;
4. fall back to `st.text_area` if the dependency is unavailable or fails to
   initialize.

The editor adapter should support:

- JSON syntax highlighting;
- monospaced text;
- large height for session JSON;
- compact height for smaller artifact/settings snippets;
- stable Streamlit keys;
- explicit apply buttons outside the editor;
- no automatic mutation of the active session or settings while typing.

Readonly JSON display can use Streamlit's built-in syntax-highlighted code
rendering. Editable JSON should not rely on `st.code` because it is readonly.

## New Draft Session

`New draft session` should create a minimal valid `CoreSession` for editing.
The implementation may use a small helper that builds required child models,
but it should not introduce a bespoke actor setup form. The resulting session is
only a starter JSON object.

The helper should set clearly technical defaults, such as:

- session id: `session-viewer-draft`
- status: `draft`
- scene id: `scene`
- scene description: empty string
- actors: an empty list or minimal editable actor entries only if needed for
  immediate validation

If an empty actor list is valid under `CoreSession`, prefer that because it
keeps the draft neutral. Runtime commands can then validate that actors exist
before rehearsal or take execution.

## Session Load And Save

`session_io.py` should support:

- list saved session JSON files under `settings.runs_dir / "sessions"`;
- load a selected saved session file;
- load an explicit path from a text input;
- save to the default `SessionService.save_to_json_file` path;
- save to an explicit path.

Loading should validate the payload as a `CoreSession`. Where the existing
`SessionService.create_from_json_file` phase requirement is useful, infer the
phase from the `status` field and use that service path. Legacy rehearsal
payload migration should stay in `SessionService`.

Saving must write `session.model_dump(mode="json")` with indentation and ASCII
JSON, matching the existing service convention.

## Runtime Commands

`commands.py` should own service calls and return small result objects that the
UI can apply to state.

Full rehearsal:

```text
active CoreSession
  -> SessionService(settings=active_settings).start_rehearsal
  -> updated CoreSession
```

Stage debug:

```text
selected ActorConfig + active Scene
  -> RehearsalService.generate_pre_read_query
  -> UI partial pre_read_query
  -> RehearsalService.retrieve_rehearsal_fragments
  -> UI partial retrieved_chunks
  -> RehearsalService.generate_post_read_instruction
  -> UI partial post_read_instruction
  -> commit complete ActorRehearsalResult into active session
```

Take:

```text
active CoreSession + director instruction + max turns
  -> SessionService(settings=active_settings).run_take
  -> updated CoreSession
```

Use `asyncio.run` for v1 button handlers. Do not add a background worker
or event queue in the first version. The page can block while a command runs.

## Rehearsal Stage State

Partial stage artifacts cannot be stored directly in
`CoreSession.rehearsal_results` because `ActorRehearsalResult` requires a
complete post-read instruction and provenance.

Store partial artifacts in UI state by actor id:

```text
actor_id ->
  pre_read_query: RehearsalQuery | None
  retrieved_chunks: list[RetrievedChunk]
  post_read_instruction: ActorRehearsalInstruction | None
  error: str
```

`Commit actor rehearsal result` is enabled only when:

- selected actor exists in `session.actors`;
- pre-read query exists;
- retrieved chunks exist;
- post-read instruction exists;
- instruction supporting sources validate against the actor and selected corpus.

Commit behavior:

- create an `ActorRehearsalResult` with `status="complete"` and full
  provenance;
- replace any existing rehearsal result for that actor;
- preserve other actors' rehearsal results;
- set session status to `ready` only when one valid rehearsal result exists for
  every actor and service invariants pass;
- clear `latest_take_result` and `latest_director_instruction` if rehearsal
  results changed.

## Settings Viewer And Editor

The settings panel is JSON-first, like the session editor, but uses the existing
sectioned `settings.json` shape rather than dumping resolved `Settings`
directly.

Show:

- effective resolved settings JSON with secrets redacted;
- raw editable `settings.json` JSON;
- `Apply settings JSON`;
- `Save settings.json`;
- `Reload settings from disk`;
- a credential status indicator, such as OpenRouter key present or missing.

`openrouter_api_key` is never displayed and never written to `settings.json`.
It remains environment-driven through `OPENROUTER_API_KEY`.

Applying settings:

1. parse the editable settings JSON;
2. validate section shape;
3. build page-local `Settings` using the same rules as `load_settings`;
4. replace active settings in page state;
5. rebuild service instances on the next command;
6. keep the active `CoreSession` unchanged.

Saving settings:

1. sanitize editable payload;
2. preserve the approved sections:
   - `paths`
   - `provider`
   - `embeddings`
   - `llm`
   - `rehearsal`
   - `async_limits`
3. remove any secret keys;
4. prefer relative paths when a path is under `project_root`;
5. write to project `settings.json`;
6. reload/apply the saved settings or show an explicit follow-up status.

## Error Handling

Show errors plainly and keep previous valid state when a command fails.

Common validation errors:

- session editor JSON is not valid JSON;
- session editor JSON is not a JSON object;
- `CoreSession` validation fails;
- settings editor JSON is not valid JSON;
- JSON editor component fails to load, in which case the page should fall back
  to a plain textarea and show a compact warning;
- settings section shape is invalid;
- no actor selected for a stage command;
- no actors configured for rehearsal or take;
- missing rehearsal query before retrieval;
- missing retrieved chunks before post-read;
- missing committed rehearsal result before take;
- missing model/API key/runtime provider configuration.

Do not swallow service exceptions. Display the message in the technical status
area and leave the previous active session in place unless the service returned
a valid updated session.

## Testing

Add focused tests for non-Streamlit logic.

Session editor:

- serializes a `CoreSession` to JSON;
- rejects invalid JSON;
- rejects non-object JSON;
- validates edited JSON into `CoreSession`.

Session IO:

- lists session JSON files from `runs/sessions`;
- loads a valid session file;
- saves a session using existing JSON conventions;
- preserves legacy migration through `SessionService` where applicable.

Settings IO:

- reads raw sectioned `settings.json`;
- redacts effective settings output;
- rejects invalid section shapes;
- does not write `openrouter_api_key`;
- saves paths in the expected section shape;
- validates saved payload through config loading rules.

Editor components:

- renders through the syntax-highlighted editor adapter when the optional
  component is installed;
- falls back to a plain Streamlit textarea when the optional component is not
  installed;
- preserves editor text and Streamlit keys across reruns.

Commands:

- full rehearsal command delegates to a supplied/fake `SessionService`;
- stage commit replaces the selected actor result only;
- stage commit refuses incomplete partial artifacts;
- take command delegates to a supplied/fake `SessionService`.

Handoff:

- accepts exactly one session source;
- validates raw JSON object/string;
- validates file path input;
- rejects ambiguous multiple-source input.

Manual verification:

```powershell
streamlit run char_lab_session_viewer/app.py
```

Check:

- settings viewer loads and redacts secret state;
- session and settings editors provide a readable JSON editing experience;
- settings edits can apply page-locally;
- sanitized settings can be saved and reloaded;
- a session can be loaded from `runs/sessions`;
- a session can be loaded from an explicit path;
- session JSON edits apply only when the button is clicked;
- invalid session JSON leaves the previous active session in place;
- full rehearsal updates session status and rehearsal results;
- stage debug artifacts stay separate until committed;
- run take updates the dialogue window and session JSON;
- save buttons write session JSON.

## Risks

Dynamic session editing through raw JSON is less friendly than widgets, but it
keeps the UI lightweight and avoids hard-coded assumptions about actor count or
nested model fields.

Writing settings is sensitive because `Settings` is a resolved runtime model
while `settings.json` is a sectioned configuration file. The implementation
must edit and save the sectioned file shape, not a direct dump of resolved
`Settings`.

Blocking Streamlit button handlers are acceptable for v1 but may feel slow
during LLM calls. A background worker can be a later improvement if the
technical helper proves useful.

The new page must not drift into ProducerAgent behavior. Runtime actions remain
explicit button commands.

## Approval Notes

Approved design choices:

- separate package named `char_lab_session_viewer`;
- live beside the current ProducerAgent Streamlit UI;
- reusable page module named `session_page.py`;
- JSON-first session editing with explicit apply;
- support both full rehearsal and stage debug controls;
- partial rehearsal stage artifacts live in UI state until committed;
- include settings viewer/editor;
- support writing sanitized settings changes back to `settings.json`;
- no ProducerAgent dependency.
