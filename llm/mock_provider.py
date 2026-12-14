"""Deterministic offline LLM stand-in. No network, no randomness, no API key."""
from __future__ import annotations

import re

from backend.schemas.models import LLMRiskAnalysis, RiskLevel, SOPReference
from llm.base import LLMProvider

# Deliberately simpler (and less cautious) than safety/rules.py so tests can show rules overriding the LLM.
_HIGH = re.compile(r"\b(die|dead|suicid\w*|kill|hurt\w* myself|hopeless|no way out|end (it|my life))\b", re.I)
_MID = re.compile(
    r"\b(panic|isolated|crying|can'?t cope|falling apart|see (the|any) point|(feels?|seems?) pointless|"
    r"nothing (feels?|seems?) meaningful|want everything to stop|stopped responding|avoiding|cancelling|"
    r"lost interest|don'?t feel interested|concentrat\w*|keep pretending|pretending to be happy|disconnected)\b|"
    r"(?<!not )(?<!not feel )(?<!do not feel )\b(lonely|alone|exhausted)\b",
    re.I,
)

SUPPORT_TEMPLATES = {
    RiskLevel.LOW: (
        "Thank you for sharing this. It sounds like you're under some pressure, and that is a very human thing to feel. "
        "Small steps such as short breaks, a steady routine, and talking things through with someone you trust can help. "
        "If things start to feel heavier, support is available."
    ),
    RiskLevel.MODERATE: (
        "Thank you for telling me how you're feeling. What you describe sounds hard, and you don't have to carry it alone. "
        "Talking with someone you trust or a trained support person can make a real difference."
    ),
    RiskLevel.HIGH: (
        "I'm really glad you said something, and I'm taking what you wrote seriously. You deserve support right now. "
        "Please consider reaching out to someone you trust or one of the "
        "support lines below, and if you ever feel unsafe, contact emergency services."
    ),
}


class MockLLMProvider(LLMProvider):
    name = "mock"
    is_mock = True

    def analyze_risk(self, message: str, context: str | None = None) -> LLMRiskAnalysis:
        if _HIGH.search(message):
            return LLMRiskAnalysis(level=RiskLevel.HIGH, confidence=0.72, rationale="Mock: high-concern vocabulary present.")
        if _MID.search(message):
            return LLMRiskAnalysis(level=RiskLevel.MODERATE, confidence=0.66, rationale="Mock: emotional-distress vocabulary present.")
        return LLMRiskAnalysis(level=RiskLevel.LOW, confidence=0.6, rationale="Mock: no notable concern vocabulary.")

    def generate_response(self, level: RiskLevel, signal_labels: list[str], sop_refs: list[SOPReference]) -> str:
        return SUPPORT_TEMPLATES.get(level, SUPPORT_TEMPLATES[RiskLevel.HIGH])