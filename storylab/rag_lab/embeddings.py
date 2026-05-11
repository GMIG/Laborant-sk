from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from storylab.rag_lab.config import Settings


class DeterministicHashEmbeddings(Embeddings):
    """Small local embedding fallback for smoke tests and offline development."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"\b[\w']+\b", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def get_embedding_function(settings: Settings) -> Embeddings:
    model = settings.embedding_model
    api_key = settings.openrouter_api_key
    if model and api_key:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=model,
            api_key=SecretStr(api_key),
            base_url=settings.openrouter_base_url,
        )

    return DeterministicHashEmbeddings()
