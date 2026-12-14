"""Optional OpenAI-compatible provider (Groq, OpenAI, local servers). Standard library only.

It is advisory: the risk agent merges its output through guardrails.merge_levels, so it can never lower a level
set by deterministic rules. Any failure raises LLMError and the pipeline falls back to deterministic behaviour.
This provider has NOT been exercised against a live endpoint in this repository's automated tests.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from backend.schemas.models import LLMRiskAnalysis, RiskLevel, SOPReference
from llm.base import LLMError, LLMProvider

_RISK_SYSTEM = (
    "You assist a mental-wellness workflow triage demo. Do NOT diagnose or recommend medication. "
    "Classify the message into one workflow category: LOW, MODERATE, HIGH or CRITICAL; when unsure choose the higher one. "
    'Reply with JSON only: {"level": "...", "confidence": 0-1, "rationale": "one short sentence"}.'
)
_RESP_SYSTEM = (
    "Write a brief (max 90 words), warm, non-judgmental reply. No diagnosis, no medication advice, no promises, "
    "no phone numbers or links (they are added separately), never blame or dismiss. Encourage human support."
)


class RealLLMProvider(LLMProvider):
    name = "real"

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 20.0):
        if not api_key:
            raise LLMError("No LLM_API_KEY configured")
        self.api_key, self.base_url, self.model, self.timeout = api_key, base_url.rstrip("/"), model, timeout

    def _chat(self, system: str, user: str) -> str:
        body = json.dumps({"model": self.model, "temperature": 0,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 (configured URL)
                return json.loads(resp.read())["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError, OSError) as exc:
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc

    def analyze_risk(self, message: str, context: str | None = None) -> LLMRiskAnalysis:
        raw = self._chat(_RISK_SYSTEM, message + (f"\nContext: {context}" if context else ""))
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
            return LLMRiskAnalysis(level=RiskLevel(str(data["level"]).upper()),
                                   confidence=float(data.get("confidence", 0.5)), rationale=str(data.get("rationale", ""))[:300])
        except Exception as exc:
            raise LLMError("Unparseable LLM risk output") from exc

    def generate_response(self, level: RiskLevel, signal_labels: list[str], sop_refs: list[SOPReference]) -> str:
        sops = "; ".join(f"{r.source} {r.section}" for r in sop_refs) or "none"
        return self._chat(_RESP_SYSTEM, f"Workflow level: {level.value}. Signals: {', '.join(signal_labels) or 'none'}. SOP: {sops}.").strip()
