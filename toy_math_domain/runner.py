from __future__ import annotations

import asyncio
import json
import socket
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage

from char_lab.config import Settings, load_settings
from char_lab.llm.client import build_chat_model
from char_lab.models import LLMSettings
from char_lab.runtime_logging import duration_ms, invocation_config
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt


def _error_text(error: BaseException) -> str:
    message = str(error)
    if message:
        return f"{type(error).__name__}: {message}"
    return type(error).__name__


async def _ensure_provider_available(
    *,
    settings: Settings,
    provider: ModelProvider,
    timeout_seconds: float,
) -> None:
    if provider != "ollama":
        return

    timeout = max(0.1, min(timeout_seconds, 2.0))
    await asyncio.to_thread(
        _ensure_ollama_socket_available,
        settings.ollama_base_url,
        timeout,
    )


def _ensure_ollama_socket_available(base_url: str, timeout: float) -> None:
    parsed = urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise RuntimeError(f"Ollama base URL is invalid: {base_url}")

    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    else:
        port = 80

    with socket.create_connection((host, port), timeout=timeout):
        return


def _invoke_ollama_sync(
    *,
    base_url: str,
    model: str,
    prompt: str,
    timeout_seconds: float,
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 64,
        },
    }
    request = Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=max(0.1, timeout_seconds)) as response:
        response_payload = json.loads(response.read().decode("utf-8"))

    if not isinstance(response_payload, dict):
        raise RuntimeError("Ollama response must be a JSON object")

    message = response_payload.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]

    raise RuntimeError("Ollama response did not contain message content")


async def _invoke_ollama(
    *,
    settings: Settings,
    model: str,
    prompt: str,
    timeout_seconds: float,
) -> str:
    return await asyncio.to_thread(
        _invoke_ollama_sync,
        base_url=settings.ollama_base_url,
        model=model,
        prompt=prompt,
        timeout_seconds=timeout_seconds,
    )


def _failed_result(
    *,
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    provider: ModelProvider,
    prompt: str,
    error: BaseException | str,
    started_at: float,
) -> MathModelResult:
    error_text = error if isinstance(error, str) else _error_text(error)
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt=prompt,
        raw_output="",
        success=False,
        error=error_text,
        metadata={
            "provider": provider,
            "duration_ms": duration_ms(started_at),
        },
    )


async def _run_math_model_async(
    *,
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    provider: ModelProvider,
    prompt: str,
    timeout_seconds: float,
    started_at: float,
) -> MathModelResult:
    settings = load_settings()
    if provider == "ollama":
        await _ensure_provider_available(
            settings=settings,
            provider=provider,
            timeout_seconds=timeout_seconds,
        )
        raw_output = await _invoke_ollama(
            settings=settings,
            model=model,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
    else:
        llm_settings = LLMSettings(
            provider=provider,
            model=model,
            temperature=0,
            max_tokens=64,
        )
        chat = build_chat_model(settings=settings, llm_settings=llm_settings)
        response = await asyncio.wait_for(
            chat.ainvoke(
                [HumanMessage(content=prompt)],
                config=invocation_config(
                    phase="toy_math_domain",
                    provider=provider,
                    model=model,
                ),
            ),
            timeout=timeout_seconds,
        )
        raw_output = str(response.content).strip()

    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt=prompt,
        raw_output=raw_output.strip(),
        success=True,
        error=None,
        metadata={
            "provider": provider,
            "duration_ms": duration_ms(started_at),
        },
    )


def run_math_model(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str = "llama3.2:3b",
    *,
    provider: ModelProvider = "ollama",
    timeout_seconds: float = 30.0,
) -> MathModelResult:
    started_at = perf_counter()
    prompt = build_math_prompt(operation, presentation)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return _failed_result(
            operation=operation,
            presentation=presentation,
            model=model,
            provider=provider,
            prompt=prompt,
            error="RuntimeError: run_math_model cannot run inside an active event loop",
            started_at=started_at,
        )

    try:
        return asyncio.run(
            _run_math_model_async(
                operation=operation,
                presentation=presentation,
                model=model,
                provider=provider,
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                started_at=started_at,
            )
        )
    except Exception as error:
        return _failed_result(
            operation=operation,
            presentation=presentation,
            model=model,
            provider=provider,
            prompt=prompt,
            error=error,
            started_at=started_at,
        )
