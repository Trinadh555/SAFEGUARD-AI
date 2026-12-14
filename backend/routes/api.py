"""FastAPI routes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from agents.escalation_agent import ReviewError
from backend.schemas.models import (DISCLAIMER, AssessRequest, AssessResponse, AuditEntry, ReviewCase,
                                    ReviewDecisionRequest, RiskLevel)
from backend.services import MockModeUnavailable, Services

router = APIRouter()


def _svc(request: Request) -> Services:
    return request.app.state.services


@router.get("/health")
def health(request: Request):
    s = _svc(request)
    return {"status": "ok", "mock_mode_default": s.settings.mock_mode, "real_llm_configured": s.settings.real_llm_available,
            "sop_index": s.retriever.index_backend if s.retriever else "unavailable", "disclaimer": DISCLAIMER}


@router.post("/api/assess", response_model=AssessResponse)
def assess(req: AssessRequest, request: Request):
    try:
        return _svc(request).assess(req)
    except MockModeUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/cases")
def list_cases(request: Request, limit: int = Query(50, ge=1, le=500), level: RiskLevel | None = None):
    rows = _svc(request).db.list_cases(limit, level.value if level else None)
    for r in rows:
        r.pop("result_json", None)
    return {"count": len(rows), "cases": rows}


@router.get("/api/cases/{case_id}")
def get_case(case_id: str, request: Request):
    detail = _svc(request).case_detail(case_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return detail


@router.get("/api/reviews/pending", response_model=list[ReviewCase])
def pending_reviews(request: Request):
    return [ReviewCase(**r) for r in _svc(request).db.list_reviews("pending")]


@router.post("/api/reviews/{case_id}/decision", response_model=ReviewCase)
def review_decision(case_id: str, body: ReviewDecisionRequest, request: Request):
    try:
        return _svc(request).review_decision(case_id, body)
    except KeyError:
        raise HTTPException(status_code=404, detail="No review case for this case ID")
    except ReviewError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/api/audit/{case_id}", response_model=list[AuditEntry])
def audit(case_id: str, request: Request):
    s = _svc(request)
    if s.db.get_case(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return s.audit_trail(case_id)


@router.get("/api/scenarios")
def scenarios(request: Request):
    return _svc(request).scenarios()
