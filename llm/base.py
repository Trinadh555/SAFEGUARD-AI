"""Common LLM provider interface. Providers can only *suggest*; deterministic rules decide."""
from __future__ import annotations

from abc import ABC, abstractmethod

from backend.schemas.models import LLMRiskAnalysis, RiskLevel, SOPReference


class LLMError(RuntimeError):
    """Raised by providers on any failure; agents catch it and fall back to deterministic behaviour."""


class LLMProvider(ABC):
    name: str = "base"
    is_mock: bool = False

    @abstractmethod
    def analyze_risk(self, message: str, context: str | None = None) -> LLMRiskAnalysis:
        """Return an advisory risk analysis. May raise LLMError."""

    @abstractmethod
    def generate_response(self, level: RiskLevel, signal_labels: list[str],
                          sop_refs: list[SOPReference]) -> str:
        """Return a short, supportive user-facing message (no resources; those are appended from config)."""
