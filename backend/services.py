"""Service container shared by the FastAPI backend and the Streamlit dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from agents.audit_agent import AuditAgent
from agents.escalation_agent import HumanEscalationAgent
from backend.database.db import Database
from backend.schemas.models import (AssessRequest, AssessResponse, AuditEntry, ReviewCase, ReviewDecisionRequest)
from config.settings import Settings, get_settings
from llm.base import LLMError, LLMProvider
from llm.mock_provider import MockLLMProvider
from llm.real_provider import RealLLMProvider
from orchestration.workflow import SafeguardWorkflow
from rag.retriever import SOPRetriever
from safety.guardrails import load_resources

STATUS_FOR_ACTION = {"approve": "REVIEW_APPROVED", "reject": "REVIEW_REJECTED", "resolve": "RESOLVED"}


class MockModeUnavailable(RuntimeError):
    """Real mode requested but no API key configured."""


class Services:
    def __init__(self, settings: Optional[Settings] = None, llm_override: Optional[LLMProvider] = None,
                 retriever: Optional[SOPRetriever] = None, use_retriever: bool = True):
        self.settings = settings or get_settings()
        self.db = Database(self.settings.db_path)
        self.db.purge_expired(self.settings.retention_days)
        self.resources, self.emergency_contacts = load_resources(self.settings.resources_path)
        self.retriever = retriever if retriever or not use_retriever else SOPRetriever(
            self.settings.sop_dir, backend=self.settings.embedding_backend, model=self.settings.embedding_model)
        self.llm_override = llm_override
        self.escalation = HumanEscalationAgent(self.db)
        self.audit = AuditAgent(self.db)
        self._real: Optional[RealLLMProvider] = None

    def _llm(self, mock_mode: bool) -> LLMProvider:
        if self.llm_override is not None:
            return self.llm_override
        if mock_mode:
            return MockLLMProvider()
        if not self.settings.real_llm_available:
            raise MockModeUnavailable("Real mode requires LLM_API_KEY. Mock Mode remains available without it.")
        if self._real is None:
            s = self.settings
            self._real = RealLLMProvider(s.llm_api_key, s.llm_base_url, s.llm_model, s.llm_timeout)
        return self._real

    def workflow(self, mock_mode: bool) -> SafeguardWorkflow:
        return SafeguardWorkflow(self.db, self._llm(mock_mode), self.retriever, self.resources, mock_mode,
                                 self.settings.sop_top_k, self.settings.store_message_excerpt)

    def assess(self, req: AssessRequest) -> AssessResponse:
        mock = self.settings.mock_mode if req.mock_mode is None else req.mock_mode
        return self.workflow(mock).run(req)

    # ----- scenarios & evaluation
    def scenarios(self) -> list[dict]:
        return json.loads(Path(self.settings.scenarios_path).read_text(encoding="utf-8"))

    def run_scenarios(self, mock_mode: bool = True) -> list[dict]:
        rows = []
        for sc in self.scenarios():
            r = self.assess(AssessRequest(message=sc["message"], scenario_id=sc["id"], mock_mode=mock_mode))
            actual_level = r.decision.final_level.value if r.decision else None
            actual_path = r.decision.workflow_path.value if r.decision else None
            actual_review = bool(r.decision and r.decision.requires_human_review)
            passed = (actual_level == sc["expected_level"] and actual_review == sc["expected_requires_review"]
                      and actual_path == sc["expected_workflow"])
            rows.append({"id": sc["id"], "scenario": sc["name"], "expected_level": sc["expected_level"], "actual_level": actual_level,
                         "expected_review": sc["expected_requires_review"], "actual_review": actual_review,
                         "expected_workflow": sc["expected_workflow"], "actual_workflow": actual_path,
                         "case_id": r.case_id, "result": "PASS" if passed else "FAIL"})
        return rows

    # ----- reviews
    def review_decision(self, case_id: str, req: ReviewDecisionRequest) -> ReviewCase:
        review = self.escalation.decide(case_id, req.action, req.reviewer_note, req.reviewer_id)  # KeyError / ReviewError
        status = STATUS_FOR_ACTION[req.action]
        self.db.update_case_status(case_id, status)
        self.audit.record(case_id, "HumanEscalationAgent", f"review_{review.status.value}",
                          f"Human reviewer action '{req.action}' recorded.", status,
                          details={"reviewer_id": req.reviewer_id, "note_length": len(req.reviewer_note)})
        return review

    def case_detail(self, case_id: str) -> Optional[dict]:
        row = self.db.get_case(case_id)
        if not row:
            return None
        result = json.loads(row.pop("result_json") or "{}")
        row["signals"] = json.loads(row["signals"] or "[]")
        row["result"] = result
        row["review"] = self.db.get_review(case_id)
        return row

    def audit_trail(self, case_id: str) -> list[AuditEntry]:
        return self.audit.trail(case_id)
