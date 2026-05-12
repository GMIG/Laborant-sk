# Settings Organization Design

## Context

StoryLab RAG Lab currently keeps runtime configuration in a single `Settings`
model. That model mixes filesystem paths, provider details, API-key-backed model
availability, embedding settings, rehearsal retrieval defaults, and shared LLM
generation parameters. Prompt paths are still hard-coded inside service
constructors, while run scripts separately log prompt, model, and configuration
fields.

This makes rehearsal, actor turn, and take experiments harder to reproduce and
harder to vary at runtime. The immediate goal is to organize configuration
without introducing a broad settings framework or unnecessary domain models.

## Goal

Move non-secret defaults into a JSON settings file and make LLM configuration
explicit at each public service boundary. A caller should be able to change the
model, temperature, token limit, prompt file, and reasoning options for a single
phase or a single actor turn without mutating global state.

Secrets remain in `.env`. Generated dialogue remains separate from corpus
storage. This design does not introduce full Session, Take lifecycle, Director
orchestration, prompt snapshots, or UI prompt-template management.

## Settings File

Add a project-level JSON settings file named `settings.json`, loaded by
`load_settings()`. The file should be tracked and should contain only non-secret
defaults.

Example shape:

```json
{
  "paths": {
    "corpora_dir": "corpora",
    "runs_dir": "runs"
  },
  "provider": {
    "openrouter_base_url": "https://openrouter.ai/api/v1"
  },
  "embeddings": {
    "model": null,
    "fallback_model": "deterministic-hash-v1"
  },
  "llm": {
    "rehearsal_pre_read": {
      "model": null,
      "temperature": 0,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_pre_read_query.md",
      "reasoning": null
    },
    "rehearsal_post_read": {
      "model": null,
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/rehearsal_post_read_json.md",
      "reasoning": null
    },
    "actor_turn": {
      "model": null,
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    }
  },
  "rehearsal": {
    "pre_read_query_count": 3,
    "retrieval_top_k": 3
  }
}
```

`.env` should keep only secret or machine-local values:

```text
OPENROUTER_API_KEY=
```

`OPENROUTER_BASE_URL` may remain as an environment override for local
experiments, but JSON is the normal source for non-secret provider defaults.

## Models

Add one small shared settings object:

```python
class LLMSettings(BaseModel):
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_path: Path | None = None
    reasoning: dict[str, Any] | None = None
```

Use `None` fields so a runtime override can change only one value while
inheriting the rest from the phase default.

`Settings` should expose the loaded defaults directly:

```python
class Settings(BaseModel):
    project_root: Path
    corpora_dir: Path
    runs_dir: Path
    openrouter_api_key: str | None
    openrouter_base_url: str
    embedding_model: str | None
    fallback_embedding_model: str
    rehearsal_pre_read: LLMSettings
    rehearsal_post_read: LLMSettings
    actor_turn: LLMSettings
    rehearsal_pre_read_query_count: int
    rehearsal_retrieval_top_k: int
```

Keep path resolution inside `Settings`: relative paths from JSON resolve against
`project_root`.

Update `ActorConfig` to replace loose LLM fields with `LLMSettings`:

```python
class ActorConfig(BaseModel):
    actor_id: str
    character_name: str
    based_on_character: str
    source_corpus_id: str
    llm_settings: LLMSettings | None = None
```

Remove `model_name`, `temperature`, and `current_prompt_id` from `ActorConfig`.
Remove `current_prompt_id` from `DirectorConfig` as well. `current_prompt_id` is
not used by the current codebase outside the model definitions and UML, and
`prompt_path` now covers the current prompt-selection need. Future UI/session
prompt identity can be added later when prompt snapshots exist.

## Public APIs

Use explicit runtime overrides at service boundaries. Do not rely on callers
mutating `Settings` after service construction.

Target public shapes:

```python
RehearsalService.generate_pre_read_query(
    actor: ActorConfig,
    scene: Scene,
    llm_settings: LLMSettings | None = None,
) -> RehearsalQuery

RehearsalService.retrieve_rehearsal_fragments(
    actor: ActorConfig,
    query_plan: RehearsalQuery,
    top_k: int | None = None,
) -> list[RetrievedChunk]

RehearsalService.generate_post_read_instruction(
    actor: ActorConfig,
    scene: Scene,
    fragments: list[RetrievedChunk],
    llm_settings: LLMSettings | None = None,
) -> ActorRehearsalInstruction

ActorService.generate_turn(
    actor: ActorConfig,
    instruction: ActorRehearsalInstruction,
    scene: Scene | None = None,
    recent_dialogue: list[RecentDialogueEntry] | None = None,
    llm_settings: LLMSettings | None = None,
) -> ActorTurn

TakeManager.run_take(
    actors: list[ActorConfig],
    instructions: list[ActorRehearsalInstruction],
    scene: Scene,
    max_turns: int,
    actor_llm_settings: dict[str, LLMSettings] | None = None,
) -> TakeResult
```

`TakeManager.run_take` uses a dictionary keyed by `actor_id` so each actor can
use a different model, temperature, token limit, prompt path, or reasoning
setting inside the same take. Unknown actor ids in `actor_llm_settings` should
raise `ValueError`. Missing actor ids use the normal actor-turn defaults.

## Resolution Rules

Resolve effective LLM settings immediately before each LLM invocation. Read the
prompt file at invocation time, not at service construction time. This allows the
next call to use a different prompt path without hot-reloading or shared state
mutation.

Pre-read query generation:

```text
settings.rehearsal_pre_read
< explicit llm_settings argument
```

Post-read instruction generation:

```text
settings.rehearsal_post_read
< explicit llm_settings argument
```

Actor turn generation:

```text
settings.actor_turn
< actor.llm_settings
< explicit llm_settings argument
```

Take actor turn generation:

```text
settings.actor_turn
< actor.llm_settings
< actor_llm_settings[actor.actor_id]
```

An override should merge field-by-field. A value of `None` means "inherit the
current value" rather than "clear the setting." This keeps partial overrides
small and avoids noisy call sites.

## LangChain Boundary

Keep `LLMSettings` as a StoryLab data model. LangChain has runtime-configurable
model helpers such as `init_chat_model(..., configurable_fields=...)`, but those
objects are execution abstractions, not application settings. They also do not
own StoryLab-specific values such as `prompt_path`.

Convert `LLMSettings` to LangChain constructor kwargs only at the boundary where
`ChatOpenAI` is created. Include `reasoning` only when it is not `None`.

## Logging

Every LLM-backed experiment log should record the effective resolved settings
used by that call:

- `model`
- `temperature`
- `max_tokens`
- `prompt_path`
- `reasoning`
- `openrouter_base_url`

Logs should record the resolved values, not only the JSON defaults or raw
overrides. This keeps experiments reproducible when runtime overrides are used.

## Runtime Mutation Policy

Settings objects may remain mutable because Pydantic models are mutable by
default, but mutation should not be the primary runtime API. Public functions
should prefer explicit `LLMSettings` arguments.

This design supports changing prompts or model parameters between calls. It does
not support changing an LLM request after invocation has started. For takes,
`TakeManager` resolves the active actor's settings before each generated turn,
so different actors in one take can use different prompt and model settings.

## Migration

Update existing scripts and tests to use the new settings fields. Existing CLI
flags such as `--model-name` and `--temperature` for actor turn experiments can
be mapped into an `LLMSettings` override instead of writing directly to
`ActorConfig`.

Update `.env.example` and `README.md` so model names and retrieval defaults are
documented in JSON rather than environment variables. Keep API-key instructions
in `.env.example`.

Update UML only if needed to remove the now-unused `current_prompt_id` field.
Code remains the source of truth when UML and implementation differ.

## Testing

Add focused tests for:

- `load_settings()` reads JSON defaults and resolves relative paths under
  `project_root`.
- `.env` still supplies `OPENROUTER_API_KEY`.
- Missing JSON settings use safe defaults equivalent to the current behavior
  where practical.
- LLM override merging is field-by-field and preserves inherited values.
- Pre-read generation uses `settings.rehearsal_pre_read` plus explicit
  overrides.
- Post-read generation uses `settings.rehearsal_post_read` plus explicit
  overrides.
- Actor turn generation uses `settings.actor_turn`, then `actor.llm_settings`,
  then explicit overrides.
- `TakeManager.run_take` applies per-actor settings by `actor_id`, and rejects
  unknown keys.
- Prompt files are read from the effective `prompt_path` at invocation time.
- Run log metadata includes the resolved model, temperature, max token count,
  prompt path, and reasoning settings.

## Non-Goals

- No hot-reload watcher for settings files.
- No broad `ContextManager` or heavy context builder.
- No full prompt-template registry.
- No prompt snapshots or persistent session prompt history.
- No new Session, Take lifecycle, or Director orchestration module.
- No LangChain runnable graph rewrite.
