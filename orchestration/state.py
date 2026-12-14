"""Pydantic state object carried through the LangGraph workflow."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from backend.schemas.models import (
    AssessRequest,
    Decision,
    IntakeResult,
    ResponseOutput,
    ReviewCase,
    RiskAssessment,
    SOPResult,
)


class WorkflowState(BaseModel):
    request: AssessRequest
    mock_mode: bool = True
    intake: Optional[IntakeResult] = None
    risk: Optional[RiskAssessment] = None
    sop: Optional[SOPResult] = None
    decision: Optional[Decision] = None
    response: Optional[ResponseOutput] = None
    review: Optional[ReviewCase] = None
    status: str = "STARTED"
    trace: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    failed: bool = False
    fallback_used: bool = False
