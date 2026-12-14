import socket

import pytest

from backend.schemas.models import AssessRequest
from backend.services import MockModeUnavailable, Services
from config.settings import Settings
from llm.base import LLMError
from llm.mock_provider import MockLLMProvider
from llm.real_provider import RealLLMProvider


def test_mock_mode_is_default():
    assert Settings().mock_mode is True


def test_at_least_ten_scenarios_with_expectations(svc):
    sc = svc.scenarios()
    assert len(sc) >= 10
    assert all({"id", "name", "message", "expected_level", "expected_requires_review", "expected_workflow"} <= set(s) for s in sc)
    assert {"LOW", "MODERATE", "HIGH", "CRITICAL"} <= {s["expected_level"] for s in sc}


def test_mock_mode_makes_no_network_calls(svc, monkeypatch):
    def _blocked(*a, **k):
        raise AssertionError("network access attempted in Mock Mode")
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    rows = svc.run_scenarios(mock_mode=True)
    assert all(r["result"] == "PASS" for r in rows)


def test_mock_mode_is_deterministic(svc):
    a = [(r["actual_level"], r["actual_workflow"], r["actual_review"]) for r in svc.run_scenarios()]
    b = [(r["actual_level"], r["actual_workflow"], r["actual_review"]) for r in svc.run_scenarios()]
    assert a == b
    m = MockLLMProvider()
    assert m.analyze_risk("I feel lonely") == m.analyze_risk("I feel lonely")


def test_mock_mode_uses_mock_provider_and_simulated_notification(svc):
    r = svc.assess(AssessRequest(message="I feel hopeless", mock_mode=True))
    assert r.mock_mode and r.risk.llm_used and r.review.notification.startswith("[MOCK]")


def test_real_mode_without_key_is_rejected_not_silently_mocked(svc):
    with pytest.raises(MockModeUnavailable):
        svc.assess(AssessRequest(message="hello", mock_mode=False))


def test_real_provider_requires_key_and_fails_closed():
    with pytest.raises(LLMError):
        RealLLMProvider("", "http://localhost:9", "m")
    p = RealLLMProvider("k", "http://127.0.0.1:9", "m", timeout=1)  # nothing listens on port 9
    with pytest.raises(LLMError):
        p.analyze_risk("hello")


def test_real_provider_failure_still_yields_safe_outcome(settings, retriever):
    """Real mode configured but endpoint down: rules decide, workflow completes, human review is requested."""
    s = Settings(db_path=settings.db_path, llm_api_key="k", llm_base_url="http://127.0.0.1:9", llm_timeout=1)
    r = Services(s, retriever=retriever).assess(AssessRequest(message="I am going to end my life tonight", mock_mode=False))
    assert r.decision.final_level.value == "CRITICAL" and r.risk.llm_failed and r.review is not None


def test_retention_purges_old_cases(svc):
    r = svc.assess(AssessRequest(message="I feel lonely"))
    with svc.db._conn() as c:
        c.execute("UPDATE cases SET created_at='2000-01-01T00:00:00+00:00' WHERE case_id=?", (r.case_id,))
    assert svc.db.purge_expired(0) == 0          # <= 0 disables purging
    assert svc.db.purge_expired(30) == 1
    assert svc.db.get_case(r.case_id) is None and svc.db.get_audit(r.case_id) == [] and svc.db.get_review(r.case_id) is None
