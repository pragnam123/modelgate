"""Pluggable text embedding.

`fastembed` is the production backend. `hashing` is a deterministic, offline,
dependency-free fallback so CI can exercise the semantic-cache machinery
without downloading model weights. Both emit the same dimensionality, so the
pgvector column does not change with the backend.
"""

from __future__ import annotations

import abc
import asyncio
import hashlib
import itertools
import math
import re
from functools import lru_cache

from modelgate.settings import Settings

_TOKEN_RE = re.compile(r"[a-z0-9']+")


class Embedder(abc.ABC):
    name: str
    dim: int

    @abc.abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]


def _l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        # A zero vector has undefined cosine similarity; emit a fixed unit
        # vector so empty input is merely "far from everything real".
        out = [0.0] * len(vector)
        out[0] = 1.0
        return out
    return [value / norm for value in vector]


class HashingEmbedder(Embedder):
    """Signed hashing trick over word unigrams and bigrams.

    NOT a production semantic-cache backend. It measures lexical overlap, not
    meaning, and the difference is not academic: measured on this
    implementation, "What is the capital of France?" scores 0.82 against
    "What is the capital of Germany?" but only 0.64 against "Tell me the
    capital of France". A threshold that admits the real paraphrase also
    admits the wrong country.

    Its purpose is to let CI exercise the semantic-cache machinery - scope
    isolation, TTL, thresholds, the tool-call exclusion - with no model
    download and no network. Use fastembed in production.
    """

    name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        grams = list(tokens)
        grams += [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        vector = [0.0] * self.dim
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        return _l2_normalise(vector)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


class FastEmbedEmbedder(Embedder):
    """Wraps fastembed; the model runs on CPU in a worker thread."""

    name = "fastembed"

    def __init__(self, model_name: str, dim: int) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise RuntimeError(
                "embedder=fastembed requires the 'embed' extra: pip install 'modelgate[embed]'"
            ) from exc
        self.dim = dim
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        vectors = [list(map(float, v)) for v in self._model.embed(texts)]
        for vector in vectors:
            if len(vector) != self.dim:
                raise RuntimeError(
                    f"fastembed model {self.model_name} returned dim {len(vector)}, "
                    f"but MODELGATE_EMBEDDING_DIM is {self.dim}"
                )
        return [_l2_normalise(v) for v in vectors]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)


@lru_cache(maxsize=4)
def _build(kind: str, model_name: str, dim: int) -> Embedder:
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name, dim)
    return HashingEmbedder(dim)


def get_embedder(settings: Settings) -> Embedder:
    return _build(settings.embedder, settings.fastembed_model, settings.embedding_dim)
