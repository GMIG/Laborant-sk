# LLM Message Content Normalization Design

## Problem

Reasoning-capable OpenAI-compatible models can return LangChain
`AIMessage.content` as a list of typed content items instead of a plain string.
For example, a response may include an OpenAI Responses-style `reasoning` item
followed by a final `text` item. Existing call sites use `str(message.content)`,
which stores and displays the Python representation of the list instead of the
assistant's final answer.

## Scope

Add a small shared normalization helper in `lab_core` and use it where packages
need human-readable model text. Keep model responses themselves unchanged so
tool calls and provider metadata remain available to LangChain consumers.

## Behavior

- Plain string content returns unchanged.
- A list of typed content dictionaries extracts user-visible text from items
  where `type == "text"` and `text` is a string.
- Text items with no `phase` or with `phase == "final_answer"` are accepted.
- `reasoning` items, reasoning summaries, and `encrypted_content` are ignored
  for normal display and parsing.
- If no display text is found, fall back to `str(content)` to avoid silently
  losing unexpected provider data.

## Components

- `lab_core.llm.content`: shared helpers for detecting OpenAI Responses-style
  content and converting message content to display text.
- Labrat workflow persistence: normalize final non-tool assistant messages
  before storing `LabratChatMessage.content`.
- Labrat analyser and toy math runner: normalize model output before parsing or
  stripping it.

## Testing

- Unit-test the shared helper for strings, OpenAI Responses-style reasoning plus
  final text, generic text block lists, and fallback behavior.
- Add a Labrat workflow regression test proving structured planner content is
  stored as final answer text, not a Python list string.
