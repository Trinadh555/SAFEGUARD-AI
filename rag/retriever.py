"""Vector retrieval over SOP chunks. Uses FAISS when installed, otherwise exact NumPy cosine search."""
from __future__ import annotations

import numpy as np

from backend.schemas.models import SOPReference
from rag.embeddings import Embedder, get_embedder
from rag.ingestion import Chunk, load_chunks

try:  # optional
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


class SOPRetriever:
    def __init__(self, sop_dir: str, embedder: Embedder | None = None, backend: str = "hash", model: str = "all-MiniLM-L6-v2"):
        self.embedder = embedder or get_embedder(backend, model)
        self.chunks: list[Chunk] = load_chunks(sop_dir)
        if not self.chunks:
            raise ValueError(f"No SOP chunks found in {sop_dir}")
        self._matrix = self.embedder.embed([f"{c.source}. {c.section}. {c.text}" for c in self.chunks])
        self._faiss = None
        if faiss is not None:  # pragma: no cover - depends on optional package
            self._faiss = faiss.IndexFlatIP(self._matrix.shape[1])
            self._faiss.add(self._matrix)

    @property
    def index_backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def search(self, query: str, k: int = 3) -> list[SOPReference]:
        q = self.embedder.embed([query])
        k = min(k, len(self.chunks))
        if self._faiss is not None:  # pragma: no cover
            scores, idx = self._faiss.search(q, k)
            pairs = list(zip(idx[0].tolist(), scores[0].tolist()))
        else:
            sims = (self._matrix @ q[0])
            order = np.argsort(-sims, kind="stable")[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [
            SOPReference(source=self.chunks[i].source, section=self.chunks[i].section, chunk_id=self.chunks[i].chunk_id,
                         score=round(float(s), 4), excerpt=self.chunks[i].text[:240])
            for i, s in pairs if s > 0
        ]
