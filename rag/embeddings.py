"""Embedding backends. Default is a deterministic offline hashing embedder (no downloads).
Optionally uses sentence-transformers when EMBEDDING_BACKEND=sentence-transformers."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "be", "for", "on", "with", "that", "this", "it", "as", "by", "at", "not", "may", "must"}


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing over unigrams + bigrams, L2-normalised. Deterministic and dependency-light."""

    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        toks = [t for t in re.findall(r"[a-z0-9']+", text.lower()) if t not in _STOP]
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy, optional dependency

        self.model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers/{model_name}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")


def get_embedder(backend: str = "hash", model: str = "all-MiniLM-L6-v2") -> Embedder:
    if backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(model)
        except Exception:  # missing package / no model: degrade to the offline embedder
            return HashingEmbedder()
    return HashingEmbedder()
