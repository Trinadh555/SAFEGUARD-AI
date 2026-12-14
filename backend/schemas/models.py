"""Pydantic schemas shared by agents, workflow, API and dashboard."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

DISCLAIMER = (
    "DEMONSTRATION SYSTEM: SAFEGUARD AI is a software workflow demo, not a medical device, "
    "diagnostic tool, or approved clinical protocol. It does not contact real people or emergency services."
)


class RiskLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return ["LOW", "MODERATE", "HIGH", "CRITICAL"].index(self.value)


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    RESOLVED = "resolved"


class WorkflowPath(str, Enum):
    SELF_SERVE = "SELF_SERVE_SUPPORT"
    SUPPORTED_REVIEW = "SUPPORTED_REVIEW"
    PRIORITY_REVIEW = "PRIORITY_REVIEW"
    URGENT_SAFETY = "URGENT_SAFETY"


# ---------- API requests ----------
class AssessRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    context: Optional[str] = Field(default=None, max_length=500)
    consent_to_review: bool = True
    scenario_id: Optional[str] = Field(default=None, max_length=64)
    mock_mode: Optional[bool] = None  # None -> server default

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v


class ReviewDecisionRequest(BaseModel):
    action: str = Field(..., pattern="^(approve|reject|resolve)$")
    reviewer_note: str = Field(default="", max_length=1000)
    reviewer_id: str = Field(default="reviewer-demo", max_length=64)


# ---------- agent outputs ----------
class IntakeResult(BaseModel):
    case_id: str
    message: str  # sanitised, PII-redacted text used in-memory by the pipeline
    message_hash: str
    message_length: int
    context: Optional[str] = None
    consent_to_review: bool = True
    scenario_id: Optional[str] = None
    pii_redacted: bool = False
    created_at: str


class Signal(BaseModel):
    id: str
    label: str
    category: str = "General"
    severity: RiskLevel
    source: str = "rule"  # rule | llm
    evidence: str = ""
    explanation: str = ""


class LLMRiskAnalysis(BaseModel):
    level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class RiskAssessment(BaseModel):
    level: RiskLevel
    signals: list[Signal] = []
    confidence: float = Field(ge=0.0, le=1.0)
    uncertain: bool = False
    uncertainty_reasons: list[str] = []
    explanation: str
    rules_level: RiskLevel
    llm_level: Optional[RiskLevel] = None
    llm_confidence: Optional[float] = None
    llm_used: bool = False
    llm_failed: bool = False
    llm_override_blocked: bool = False  # LLM suggested a lower level than the safety rules


class SOPReference(BaseModel):
    source: str
    section: str
    chunk_id: str
    score: float
    excerpt: str


class SOPResult(BaseModel):
    references: list[SOPReference] = []
    retrieval_ok: bool = True
    fallback_used: bool = False
    note: str = ""


class Decision(BaseModel):
    final_level: RiskLevel
    workflow_path: WorkflowPath
    actions: list[str]
    requires_human_review: bool
    urgent_safety_workflow: bool = False
    review_priority: str = "none"
    reasons: list[str] = []
    llm_overridden: bool = False


class Resource(BaseModel):
    name: str
    contact: str
    region: str
    description: str


class ResponseOutput(BaseModel):
    message: str
    resources: list[Resource] = []
    generated_by: str = "template"
    guardrail_flags: list[str] = []


class ReviewCase(BaseModel):
    case_id: str
    status: ReviewStatus = ReviewStatus.PENDING
    priority: str
    risk_level: RiskLevel
    summary: str
    signals: list[str] = []
    sop_references: list[str] = []
    recommended_action: str
    created_at: str
    updated_at: str
    reviewer_id: Optional[str] = None
    reviewer_notes: list[dict[str, Any]] = []
    notification: str = ""


class AuditEntry(BaseModel):
    id: Optional[int] = None
    case_id: str
    agent: str
    action: str
    reason: str
    workflow_status: str
    timestamp: str
    sop_references: list[str] = []
    details: dict[str, Any] = {}


class AssessResponse(BaseModel):
    case_id: str
    mock_mode: bool
    workflow_status: str
    risk: Optional[RiskAssessment] = None
    sop: Optional[SOPResult] = None
    decision: Optional[Decision] = None
    response: Optional[ResponseOutput] = None
    review: Optional[ReviewCase] = None
    trace: list[str] = []
    errors: list[str] = []
    scenario_id: Optional[str] = None
    disclaimer: str = DISCLAIMER