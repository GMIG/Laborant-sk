from __future__ import annotations

import asyncio
from dataclasses import dataclass

from storylab.rag_lab.config import Settings


@dataclass(frozen=True)
class AsyncLimits:
    actor_rehearsals: asyncio.Semaphore
    retrievals: asyncio.Semaphore
    ingestions: asyncio.Semaphore

    @classmethod
    def from_settings(cls, settings: Settings) -> AsyncLimits:
        return cls(
            actor_rehearsals=asyncio.Semaphore(
                settings.max_concurrent_actor_rehearsals
            ),
            retrievals=asyncio.Semaphore(settings.max_concurrent_retrievals),
            ingestions=asyncio.Semaphore(settings.max_concurrent_ingestions),
        )
