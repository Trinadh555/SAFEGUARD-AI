"""Central configuration. All values can be overridden through environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional convenience
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Mock Mode is ON by default. No network / API key is needed in this mode.
    mock_mode: bool = field(default_factory=lambda: _bool("MOCK_MODE", True))
    db_path: str = field(default_factory=lambda: os.environ.get("DB_PATH", str(ROOT / "safeguard.db")))
    sop_dir: str = field(default_factory=lambda: os.environ.get("SOP_DIR", str(ROOT / "data" / "sop")))
    scenarios_path: str = field(default_factory=lambda: str(ROOT / "data" / "scenarios.json"))
    resources_path: str = field(default_factory=lambda: str(ROOT / "data" / "resources.json"))
    # Data retention: cases older than N days are purged at start-up. <= 0 disables purging.
    retention_days: int = field(default_factory=lambda: int(os.environ.get("RETENTION_DAYS", "30")))
    # Privacy: by default only a hash + length of the message is stored, never the text.
    store_message_excerpt: bool = field(default_factory=lambda: _bool("STORE_MESSAGE_EXCERPT", False))
    # Embeddings: "hash" (deterministic, offline, default) or "sentence-transformers" (optional).
    embedding_backend: str = field(default_factory=lambda: os.environ.get("EMBEDDING_BACKEND", "hash"))
    embedding_model: str = field(default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    sop_top_k: int = field(default_factory=lambda: int(os.environ.get("SOP_TOP_K", "3")))
    # Optional real LLM (OpenAI-compatible endpoint, e.g. Groq). Never used in Mock Mode.
    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "llama-3.1-8b-instant"))
    llm_timeout: float = field(default_factory=lambda: float(os.environ.get("LLM_TIMEOUT", "20")))

    @property
    def real_llm_available(self) -> bool:
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    return Settings()
