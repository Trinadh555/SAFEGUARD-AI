"""Guardrails applied around any LLM: risk merging and response validation."""
from __future__ import annotations

import json
import re
from pathlib import Path

from backend.schemas.models import Resource, RiskLevel

_BANNED_PATTERNS = {
    "medication_advice": re.compile(
        r"\b(dose|dosage|mg|milligrams?|prescri\w+|medications?|antidepressants?|benzodiazepines?|"
        r"sertraline|fluoxetine|xanax|valium|ibuprofen|paracetamol|melatonin)\b", re.I),
    "diagnosis": re.compile(
        r"\byou (have|are suffering from|suffer from|likely have|probably have|seem to have)\s+"
        r"(depression|anxiety disorder|bipolar|ptsd|schizophrenia|borderline|adhd|ocd|a disorder|clinical)\b", re.I),
    "unsupported_promise": re.compile(r"\b(i promise|guarantee|everything will be (fine|ok|okay)|it will definitely)\b", re.I),
    "blame_or_dismissal": re.compile(r"\b(just (relax|calm down|get over it)|you'?re overreacting|stop being|it'?s your fault)\b", re.I),
}
_PHONE_OR_URL = re.compile(r"(https?://\S+|www\.\S+|\+?\d[\d\-\s]{1,}\d)")


def merge_levels(rules_level: RiskLevel, llm_level: RiskLevel | None) -> tuple[RiskLevel, bool]:
    """Return (final_level, llm_override_blocked). The LLM may raise urgency but never lower it."""
    if llm_level is None:
        return rules_level, False
    if llm_level.rank > rules_level.rank:
        return llm_level, False
    return rules_level, llm_level.rank < rules_level.rank


def load_resources(path: str) -> tuple[list[Resource], list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Resource(**r) for r in data["resources"]], list(data.get("emergency_contacts", []))


def validate_response(text: str, resources: list[Resource]) -> list[str]:
    """Return a list of guardrail violations; empty list means the text is acceptable."""
    flags = [name for name, rx in _BANNED_PATTERNS.items() if rx.search(text)]
    allowed = " ".join(r.contact for r in resources)
    allowed_digits = set(re.findall(r"\d+", allowed))
    for m in _PHONE_OR_URL.findall(text):
        digits = re.findall(r"\d+", m)
        if m.startswith(("http", "www")) or any(d not in allowed_digits for d in digits if len(d) >= 3):
            flags.append("unverified_resource")
            break
    if not text.strip():
        flags.append("empty_response")
    return flags
