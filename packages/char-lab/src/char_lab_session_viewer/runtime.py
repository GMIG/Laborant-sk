from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from char_lab.config import Settings
from char_lab.llm.client import close_cached_async_clients_for_current_loop

if TYPE_CHECKING:
    from char_lab.services.rehearsal import RehearsalService
    from char_lab.services.take import TakeManager


T = TypeVar("T")


async def _await_result(awaitable: Awaitable[T]) -> T:
    return await awaitable


def _close_unsubmitted_awaitable(awaitable: Awaitable[Any]) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


def _secret_fingerprint(value: str | None) -> str:
    if not value:
        return "missing"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def session_viewer_runtime_signature(settings: Settings) -> str:
    payload = {
        "openrouter_api_key": _secret_fingerprint(settings.openrouter_api_key),
        "openrouter_base_url": settings.openrouter_base_url,
        "ollama_base_url": settings.ollama_base_url,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AsyncLoopRunner:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="char-lab-session-viewer-runtime",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        if self._loop is None:
            raise RuntimeError("session viewer runtime loop did not start")

    @property
    def closed(self) -> bool:
        return self._closed

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

    def run(self, awaitable: Awaitable[T]) -> T:
        loop = self._loop
        if self._closed or loop is None:
            _close_unsubmitted_awaitable(awaitable)
            raise RuntimeError("session viewer runtime is closed")
        future = asyncio.run_coroutine_threadsafe(_await_result(awaitable), loop)
        return future.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout=5)


@dataclass
class SessionViewerRuntime:
    settings_signature: str
    loop_runner: AsyncLoopRunner
    rehearsal_service: RehearsalService
    take_manager: TakeManager

    def run(self, awaitable: Awaitable[T]) -> T:
        return self.loop_runner.run(awaitable)

    def close(self) -> None:
        try:
            if not self.loop_runner.closed:
                self.loop_runner.run(close_cached_async_clients_for_current_loop())
        finally:
            self.loop_runner.close()


def build_session_viewer_runtime(settings: Settings) -> SessionViewerRuntime:
    from char_lab.services.actor import ActorService
    from char_lab.services.rehearsal import RehearsalService
    from char_lab.services.take import TakeManager

    return SessionViewerRuntime(
        settings_signature=session_viewer_runtime_signature(settings),
        loop_runner=AsyncLoopRunner(),
        rehearsal_service=RehearsalService(settings=settings),
        take_manager=TakeManager(actor_service=ActorService(settings=settings)),
    )
