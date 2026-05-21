# Actor Ollama Provider Design

## Purpose

Allow actor turn generation to run against either OpenRouter or a local Ollama model. The change is limited to actors. Rehearsal pre-read, rehearsal post-read, ProducerAgent, and embeddings remain on their current OpenRouter or embedding paths.

## Current State

`ActorService.generate_turn()` always constructs `langchain_openai.ChatOpenAI` through `build_chat_openai_kwargs()`. Actor settings already flow through `LLMSettings`, including defaults from `settings.json`, per-actor session JSON, constructor overrides, and explicit runtime overrides.

The Streamlit UI already exposes actor model, temperature, max tokens, prompt path, and reasoning JSON. It does not expose a provider selector.

LangChain supports Ollama with `langchain-ollama` and `ChatOllama`.

## Design

Add an optional `provider` field to `LLMSettings`.

Allowed values:

- `openrouter`
- `ollama`

If `provider` is omitted, actor generation behaves as `openrouter`. This preserves existing settings files, saved sessions, and experiment inputs.

Actor generation uses a small chat-model builder:

- `provider == "openrouter"` returns `langchain_openai.ChatOpenAI`.
- `provider == "ollama"` returns `langchain_ollama.ChatOllama` with the configured Ollama base URL.
- any other provider raises a clear validation error before model invocation.

Only `ActorService` uses this provider-aware builder at first. Existing OpenRouter behavior for rehearsal and ProducerAgent remains unchanged.

## Configuration

Add an `ollama_base_url` provider setting.

Resolution order:

- `OLLAMA_BASE_URL` environment variable
- `settings.json` value at `provider.ollama_base_url`
- default `http://localhost:11434`

The address is provider-level configuration, not actor-specific configuration. Actors choose `provider` and `model`; the runtime uses the shared Ollama address for all actors using `provider: "ollama"`.

Default actor provider can be set in `settings.json`:

```json
{
  "provider": {
    "openrouter_base_url": "https://openrouter.ai/api/v1",
    "ollama_base_url": "http://localhost:11434"
  },
  "llm": {
    "actor_turn": {
      "provider": "ollama",
      "model": "llama3.1",
      "temperature": 0.2,
      "max_tokens": 800,
      "prompt_path": "prompts/take_actor_prompt.md",
      "reasoning": null
    }
  }
}
```

Per-actor saved session JSON can override the provider:

```json
{
  "llm_settings": {
    "provider": "ollama",
    "model": "llama3.1",
    "temperature": 0.2,
    "max_tokens": 800,
    "prompt_path": "prompts/take_actor_prompt.md",
    "reasoning": null
  }
}
```

This keeps actor-by-actor model comparison possible. One actor can use OpenRouter while another uses Ollama.

## UI

Add a minimal provider selectbox to each actor's Streamlit settings block.

Options:

- `openrouter`
- `ollama`

The selected value is stored in each actor's `LLMSettings`. Existing loaded sessions without a provider show `openrouter`.

No new global UI section is required.

## Runtime Behavior

For OpenRouter actor turns:

- `model` is required.
- `OPENROUTER_API_KEY` is required.
- `openrouter_base_url`, `temperature`, `max_tokens`, and `reasoning` keep their current behavior.

For Ollama actor turns:

- `model` is required.
- `OPENROUTER_API_KEY` is not required.
- The configured Ollama server must already be running. By default this is `http://localhost:11434`.
- The selected model must already be available to Ollama.
- `temperature` and `max_tokens` are passed only where supported by `ChatOllama`.
- OpenRouter-only options such as `reasoning` are ignored or omitted for Ollama.

Ollama connection and missing-model errors can bubble up from LangChain. `ActorService` will not replace those failures with the generic OpenRouter model-unavailable error.

## Files Expected To Change During Implementation

- `requirements.txt`: add `langchain-ollama`.
- `storylab/rag_lab/models.py`: add the optional provider field to `LLMSettings`.
- `storylab/rag_lab/config.py`: add `ollama_base_url` loading from environment, `settings.json`, and default local Ollama URL.
- `storylab/rag_lab/llm_client.py`: add provider-aware actor chat-model construction.
- `storylab/rag_lab/actor_service.py`: call the provider-aware builder instead of hardcoding `ChatOpenAI`.
- `char_lab_streamlit/state.py`: round-trip actor provider form state.
- `char_lab_streamlit/components.py`: render actor provider selectboxes.
- `char_lab_streamlit/session_builder.py`: clean and validate provider settings.
- `tests/`: add focused tests for config, actor service routing, and Streamlit session round-trip.
- `README.md`: document the local Ollama requirement and sample actor settings.

## Testing

Add tests for:

- default actor provider remains OpenRouter when `provider` is omitted
- OpenRouter actor calls still require `OPENROUTER_API_KEY`
- Ollama actor calls do not require `OPENROUTER_API_KEY`
- Ollama actor calls pass the configured `ollama_base_url` to `ChatOllama`
- `OLLAMA_BASE_URL` overrides `settings.json` provider configuration
- `ActorService` builds `ChatOllama` for `provider: "ollama"`
- unknown provider fails clearly
- Streamlit actor settings round-trip provider through form state and `CoreSession`

Normal verification after implementation:

```powershell
pytest -q
ruff check .
pyright
```

## Out Of Scope

- Ollama support for rehearsal pre-read.
- Ollama support for rehearsal post-read.
- Ollama support for ProducerAgent.
- Ollama embeddings.
- Automatic Ollama server startup.
- Automatic model pulling.
- Broad provider abstraction across all services.
