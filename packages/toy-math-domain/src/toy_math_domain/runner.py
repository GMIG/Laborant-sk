from __future__ import annotations

import asyncio
from time import perf_counter

from langchain_core.messages import HumanMessage

from lab_core.config import load_provider_settings
from lab_core.llm.client import build_chat_model
from lab_core.llm.content import message_content_text
from lab_core.models import LLMSettings
from lab_core.runtime_logging import duration_ms, invocation_config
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
    settings = load_provider_settings()
    llm_settings = LLMSettings(
        provider=provider,
        model=model,
        temperature=0,
        max_tokens=64,
        timeout_seconds=timeout_seconds,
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
    raw_output = message_content_text(response.content).strip()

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
