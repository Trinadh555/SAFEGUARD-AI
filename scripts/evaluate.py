"""Generate reports/evaluation_report.md (expected vs actual workflow outcomes) using an isolated temp database."""
from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.services import Services  # noqa: E402
from config.settings import Settings  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        svc = Services(Settings(db_path=str(Path(tmp) / "eval.db"), mock_mode=True))
        rows = svc.run_scenarios(mock_mode=True)
        index = svc.retriever.index_backend
        embedder = svc.retriever.embedder.name
    passed = sum(r["result"] == "PASS" for r in rows)
    lines = [
        "# SAFEGUARD AI – Evaluation Report (Mock Mode)", "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ",
        f"Retrieval: embedder `{embedder}`, index `{index}`.", "",
        f"**Scenario checks passed: {passed} / {len(rows)}**", "",
        "| ID | Scenario | Expected level | Actual level | Expected review | Actual review | Expected path | Actual path | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['id']} | {r['scenario']} | {r['expected_level']} | {r['actual_level']} | {r['expected_review']} | "
                     f"{r['actual_review']} | {r['expected_workflow']} | {r['actual_workflow']} | {r['result']} |")
    lines += ["", "## How to read this report", "",
              "- These are **10 synthetic messages written by the developers alongside the rules**. Passing them shows the pipeline "
              "routes, escalates and logs as designed (software behaviour).",
              "- They are **not** a measure of clinical effectiveness, sensitivity or specificity, and no detection accuracy is claimed. "
              "Because the rules and the scenarios were authored together, a pass here is expected and weak evidence of real-world performance.",
              "- Known gaps: keyword rules miss indirect phrasing and over-flag negated phrases (the latter intentionally); no non-English support; "
              "no evaluation on real or clinician-labelled data.",
              "- Real LLM mode and the optional sentence-transformers / FAISS paths are not covered by these results."]
    out = ROOT / "reports" / "evaluation_report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text())
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
