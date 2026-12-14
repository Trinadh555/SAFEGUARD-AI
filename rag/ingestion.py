"""SOP ingestion: parse markdown SOP files into section-level chunks with source attribution."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 700


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str   # e.g. "SOP-003 Risk Escalation"
    section: str  # e.g. "3.2 Deterministic rules lead"
    text: str


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if cur and len(cur) + len(sent) + 1 > limit:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def load_chunks(sop_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(sop_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_m = re.search(r"^#\s+(.+)$", raw, re.M)
        source = title_m.group(1).strip() if title_m else path.stem
        sections = re.split(r"^##\s+", raw, flags=re.M)[1:]
        for sec in sections:
            heading, _, body = sec.partition("\n")
            body = body.strip()
            if not body:
                continue
            for n, piece in enumerate(_split_long(body)):
                cid = f"{path.stem}::{heading.split()[0]}" + (f"::{n}" if n else "")
                chunks.append(Chunk(cid, source, heading.strip(), piece))
    return chunks
