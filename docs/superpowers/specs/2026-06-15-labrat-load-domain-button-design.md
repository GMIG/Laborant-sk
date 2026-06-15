# Labrat Load Domain Button Design

## Goal

Add a first-row `Load domain` action button that behaves like the existing
planner-backed action buttons. It should make domain loading explicit in the UI
without adding a domain picker, upload flow, or direct runtime shortcut.

## User Behavior

- The action row shows `Load domain` before `Generate script`, `Execute`, and
  `Generate report`.
- Clicking `Load domain` records a visible user chat message: `Load domain`.
- The command enters the normal planner workflow.
- The planner should call the existing `read_domain` tool.
- If the domain is already connected, clicking `Load domain` reloads the
  hardwired domain.
- After a successful `read_domain` tool call, the status row shows
  `Domain: connected`, using the existing session state behavior.

## Architecture

Use a typed workflow command, matching the existing `generate_script` pattern:

- Add `load_domain` to `WorkflowCommandKind`.
- Add `load_domain` to the workflow command label map as `Load domain`.
- Do not add a direct workflow branch. Let it fall through to the existing
  planner path.
- Add `Load domain` as the first Streamlit action button.
- Add `load_domain` to Streamlit action typing and labels.
- Update the planner prompt with a narrow rule: when the latest command is
  `load_domain`, call `read_domain`.

## Error Handling

This feature reuses existing planner/tool error handling. If the planner fails
to call `read_domain`, the failure mode is the same as any other planner command:
the chat shows the planner response or tool error events already captured by the
workflow.

## Out Of Scope

- No domain file upload.
- No domain selection UI.
- No direct `read_domain` button path.
- No new persistence or domain history.

## Tests

Add focused tests only:

- Model accepts `WorkflowCommand(kind="load_domain")`.
- Workflow records `Load domain` and sends `load_domain` through the planner path.
- Streamlit action buttons include `Load domain` first.
- Streamlit action state queues `WorkflowCommand(kind="load_domain")`.
- Planner prompt includes the `load_domain` instruction.
