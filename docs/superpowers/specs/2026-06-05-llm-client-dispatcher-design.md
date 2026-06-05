# LLM Client Dispatcher Design

## Context

Character Lab currently has multiple LLM construction paths. `ActorService`
uses `char_lab.llm.client.build_actor_chat_model`, while `RehearsalService` and
`ProducerAgent` still import and instantiate `ChatOpenAI` directly. This spreads
provider dispatch, OpenRouter kwargs, and construction policy across services.

The goal is to move chat model construction into one small dispatcher in
`char_lab/llm/client.py` and make construction lazy. The dispatcher should reuse
connection resources when later calls use different generation parameters such
as model, temperature, max token count, or reasoning options.

`char_lab_streamlit` is considered obsolete and should not drive the core
runtime design. `char_lab_session_viewer` still uses `asyncio.run(...)` around
UI actions, but this is treated as a development/admin UI constraint rather than
the primary runtime architecture.

## Research Summary

LangChain provides runtime-configurable chat model wrappers through
`init_chat_model(..., configurable_fields=...)`, but the installed LangChain
source constructs the underlying model wrapper at invocation time. This helps
with dispatch but does not, by itself, guarantee reusable underlying network
connections.

`ChatOpenAI` accepts custom HTTP clients, including `http_async_client`, and
LangChain's OpenAI integration supports native async calls. HTTPX documents
`AsyncClient` as a shareable async client with connection pooling. This makes
the reusable connection pool the right cache boundary, rather than caching a
fully parameterized chat model.

References:

- LangChain configurable models:
  https://docs.langchain.com/oss/python/langchain/models#configurable-models
- LangChain ChatOpenAI integration:
  https://docs.langchain.com/oss/python/integrations/chat/openai
- HTTPX async client API:
  https://www.python-httpx.org/api/#asyncclient
- HTTPX resource limits:
  https://www.python-httpx.org/advanced/resource-limits/

## Goals

Centralize all chat model construction in `char_lab/llm/client.py`.

Keep service code focused on prompt assembly, invocation config, parsing, and
domain behavior. Services should not import provider-specific model classes.

Reuse provider connection resources across calls with different generation
parameters.

Preserve existing provider support for OpenRouter and Ollama.

Keep the design small and explicit. Do not add a broad context manager or
general lifecycle owner.

## Non-Goals

Do not rewrite prompt assembly, parsing, runtime logging, session lifecycle, or
rehearsal behavior.

Do not introduce LangGraph for model construction or connection caching.

Do not implement a new provider beyond the existing OpenRouter and Ollama
providers.

Do not add actor tools or change ProducerAgent tool behavior.

Do not mix generated dialogue, rehearsal instructions, or corpus retrieval
state into the LLM client layer.

## Design

`char_lab/llm/client.py` will expose a general chat model construction function:

```python
def build_chat_model(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> Any: ...
```

`build_actor_chat_model` will remain as a compatibility wrapper around
`build_chat_model` so existing actor call sites and tests can migrate
incrementally without preserving a separate construction path.

The dispatcher will:

1. Resolve the effective provider, defaulting to OpenRouter when
   `LLMSettings.provider` is absent.
2. Validate required provider inputs.
3. Build provider-specific kwargs from `Settings` and `LLMSettings`.
4. Attach cached connection resources where useful.
5. Return the appropriate LangChain chat model instance.

Direct `ChatOpenAI` imports in `RehearsalService` and `ProducerAgent` will be
replaced with calls to `build_chat_model`. `ActorService` can keep using
`build_actor_chat_model` because that wrapper will delegate to the same
dispatcher.

## Cache Boundary

The logical cache key represents connection identity, not generation behavior.

OpenRouter cache key fields:

- provider
- base URL
- API key fingerprint

The API key fingerprint must not expose the raw secret. It can be a short digest
or another non-secret identity marker derived inside `client.py`.

The cache key must not include:

- model
- temperature
- max token count
- reasoning options
- prompt path

Those are generation or prompt parameters and may vary from call to call while
using the same connection pool.

The first OpenRouter call for a cache key lazily creates reusable HTTPX client
resources. The cache should store both sync and async clients when practical so
fresh `ChatOpenAI` wrappers do not create throwaway sync clients while async
invocations reuse the async pool. Later OpenRouter calls with the same logical
connection key and compatible runtime scope reuse those resources and construct
a fresh `ChatOpenAI` wrapper with the current generation parameters.

For async resources, the physical cache key should also include the current
runtime scope needed for safety, such as a running event loop identity. This is
not a generation parameter and does not change model behavior. It only prevents
an async HTTP client created under one short-lived loop from being reused under
another loop. Competing tasks inside the same loop still share the same cached
pool.

Ollama construction should stay explicit and provider-specific. If `ChatOllama`
does not expose the same useful HTTP client injection boundary, the dispatcher
can initially keep Ollama as a direct wrapper construction path without a
connection pool cache. The public call path should still be centralized.

## Concurrency

Competing async calls with the same provider, base URL, API key, and async
runtime scope should share one cached connection pool. HTTPX's `AsyncClient` is
designed to be shared between tasks and manages pooled connections internally.

The dispatcher should not create a second connection pool merely because two
actor turns or rehearsal calls run concurrently. A second pool is appropriate
when connection identity differs, for example:

- different provider
- different OpenRouter base URL
- different API key identity

If future load testing shows pool saturation, tune HTTPX connection limits
before introducing parallel duplicate pools for the same connection identity.

Because `char_lab_session_viewer` uses `asyncio.run(...)`, the implementation
must not reuse an event-loop-bound async HTTP client across different
short-lived loops. A loop-aware async resource cache satisfies this without
letting the development UI drive service behavior.

## Service Flow

Pre-read rehearsal:

```text
RehearsalService.generate_pre_read_query
  -> resolve_pre_read_llm_settings
  -> build_chat_model(settings, effective_llm)
  -> chat.ainvoke(messages, invocation_config(...))
  -> parse rehearsal query JSON
```

Post-read rehearsal:

```text
RehearsalService.generate_post_read_instruction
  -> resolve_post_read_llm_settings
  -> build_chat_model(settings, effective_llm)
  -> chat.ainvoke(messages, invocation_config(...))
  -> remove source echoes and build instruction
```

Actor turn:

```text
ActorService.generate_turn
  -> resolve_turn_llm_settings
  -> build_chat_model(settings, effective_llm)
  -> chat.ainvoke(messages, invocation_config(...))
  -> parse ACTION and LINE
```

Producer agent:

```text
ProducerAgent._build_agent_app
  -> _resolve_llm_settings
  -> build_chat_model(settings, effective_llm)
  -> create_agent(model=chat, tools=self.tools, system_prompt=...)
```

## Error Handling

Provider validation errors remain explicit and close to construction:

- missing OpenRouter API key
- missing model
- unsupported provider

Existing service-level error messages may be preserved where tests rely on
phase-specific wording, but the underlying construction should flow through the
dispatcher.

## Testing

Add or update tests in `tests/llm/test_client.py` to cover:

- `build_chat_model` defaults to OpenRouter.
- OpenRouter kwargs still map `model`, `base_url`, `temperature`,
  `max_completion_tokens`, and optional `reasoning`.
- OpenRouter connection resources are created lazily.
- Repeated OpenRouter calls with the same connection identity reuse the cached
  resource.
- Different base URLs or API key identities create separate cached resources.
- Generation parameters do not affect connection cache identity.
- Ollama still dispatches through the same public function.
- Unknown providers still raise a clear error.

Update service tests to monkeypatch the `client.py` dispatcher rather than
patching `langchain_openai.ChatOpenAI` at service call sites where practical.
Keep test changes focused on construction routing; do not rewrite prompt or
parsing tests unnecessarily.

## Migration Notes

The implementation should be small and staged:

1. Add generic dispatcher and connection cache in `client.py`.
2. Keep existing helper names where useful for compatibility.
3. Move rehearsal and producer services to the dispatcher.
4. Update tests to assert construction flows through `client.py`.
5. Run the normal verification workflow.

No behavior change is intended for prompt content, invocation metadata, actor
turn parsing, rehearsal query parsing, ProducerAgent tool handling, or session
state transitions.
