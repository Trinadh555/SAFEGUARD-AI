import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture
def client(svc):
    return TestClient(create_app(svc))


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["mock_mode_default"] is True and "DEMONSTRATION" in j["disclaimer"]


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "   "}, {"message": "x" * 2001}, {"message": "ok", "context": "y" * 501}])
def test_assess_validation(client, body):
    assert client.post("/api/assess", json=body).status_code == 422


def test_assess_and_fetch_case_and_audit(client):
    r = client.post("/api/assess", json={"message": "I feel hopeless", "scenario_id": "custom"})
    assert r.status_code == 200
    j = r.json()
    cid = j["case_id"]
    assert j["decision"]["final_level"] == "HIGH" and j["mock_mode"] is True and j["review"]["status"] == "pending"
    assert client.get(f"/api/cases/{cid}").json()["workflow_status"] == "AWAITING_HUMAN_REVIEW"
    assert client.get("/api/cases").json()["count"] == 1
    assert client.get("/api/cases", params={"level": "HIGH"}).json()["count"] == 1
    assert client.get("/api/cases", params={"level": "BOGUS"}).status_code == 422
    audit = client.get(f"/api/audit/{cid}").json()
    assert len(audit) >= 7 and audit[0]["agent"] == "IntakeAgent"


def test_review_flow_and_errors(client):
    cid = client.post("/api/assess", json={"message": "I am going to end my life tonight"}).json()["case_id"]
    pend = client.get("/api/reviews/pending").json()
    assert [p["case_id"] for p in pend] == [cid] and pend[0]["priority"] == "urgent"
    url = f"/api/reviews/{cid}/decision"
    assert client.post(url, json={"action": "bogus"}).status_code == 422
    assert client.post(url, json={"action": "approve", "reviewer_note": "ok"}).json()["status"] == "approved"
    assert client.post(url, json={"action": "reject"}).status_code == 409
    assert client.post(url, json={"action": "resolve"}).json()["status"] == "resolved"
    assert client.get("/api/reviews/pending").json() == []
    assert client.post("/api/reviews/NOPE/decision", json={"action": "approve"}).status_code == 404


def test_not_found(client):
    assert client.get("/api/cases/NOPE").status_code == 404
    assert client.get("/api/audit/NOPE").status_code == 404


def test_scenarios_endpoint(client):
    assert len(client.get("/api/scenarios").json()) >= 10


def test_real_mode_without_key_returns_400(client):
    assert client.post("/api/assess", json={"message": "hi", "mock_mode": False}).status_code == 400
