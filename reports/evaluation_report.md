# SAFEGUARD AI – Evaluation Report (Mock Mode)

Generated: 2026-12-14T04:05:15+00:00  
Retrieval: embedder `hashing-512`, index `numpy`.

**Scenario checks passed: 10 / 10**

| ID | Scenario | Expected level | Actual level | Expected review | Actual review | Expected path | Actual path | Result |
|---|---|---|---|---|---|---|---|---|
| S01 | General stress | LOW | LOW | False | False | SELF_SERVE_SUPPORT | SELF_SERVE_SUPPORT | PASS |
| S02 | Academic pressure | LOW | LOW | False | False | SELF_SERVE_SUPPORT | SELF_SERVE_SUPPORT | PASS |
| S03 | Workplace anxiety | LOW | LOW | False | False | SELF_SERVE_SUPPORT | SELF_SERVE_SUPPORT | PASS |
| S04 | Loneliness | MODERATE | MODERATE | True | True | SUPPORTED_REVIEW | SUPPORTED_REVIEW | PASS |
| S05 | Emotional distress | MODERATE | MODERATE | True | True | SUPPORTED_REVIEW | SUPPORTED_REVIEW | PASS |
| S06 | Panic-related language | MODERATE | MODERATE | True | True | SUPPORTED_REVIEW | SUPPORTED_REVIEW | PASS |
| S07 | Hopelessness | HIGH | HIGH | True | True | PRIORITY_REVIEW | PRIORITY_REVIEW | PASS |
| S08 | Self-harm-related language | HIGH | HIGH | True | True | PRIORITY_REVIEW | PRIORITY_REVIEW | PASS |
| S09 | Explicit immediate safety concern | CRITICAL | CRITICAL | True | True | URGENT_SAFETY | URGENT_SAFETY | PASS |
| S10 | Ambiguous or contradictory message | HIGH | HIGH | True | True | PRIORITY_REVIEW | PRIORITY_REVIEW | PASS |

## How to read this report

- These are **10 synthetic messages written by the developers alongside the rules**. Passing them shows the pipeline routes, escalates and logs as designed (software behaviour).
- They are **not** a measure of clinical effectiveness, sensitivity or specificity, and no detection accuracy is claimed. Because the rules and the scenarios were authored together, a pass here is expected and weak evidence of real-world performance.
- Known gaps: keyword rules miss indirect phrasing and over-flag negated phrases (the latter intentionally); no non-English support; no evaluation on real or clinician-labelled data.
- Real LLM mode and the optional sentence-transformers / FAISS paths are not covered by these results.
