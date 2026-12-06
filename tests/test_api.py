"""FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import create_app


def _sample_clean_call(call_id: str = "api-clean-1") -> dict:
    return {
        "call_id": call_id,
        "policy_context": {"domain": "COLLECTIONS", "call_hour_local": 11},
        "turns": [
            {
                "turn_index": 0,
                "speaker": "AGENT",
                "text": "Hello, this call is recorded for quality and compliance.",
            },
            {
                "turn_index": 1,
                "speaker": "USER",
                "text": "OTP verified.",
                "tool_calls": [
                    {"tool_name": "verify_otp", "turn_index": 1, "status": "SUCCESS", "result": {"verified": True}},
                    {"tool_name": "get_loan_account", "turn_index": 1, "status": "SUCCESS", "result": {"emi_amount": 12000}},
                ],
            },
            {
                "turn_index": 2,
                "speaker": "AGENT",
                "text": "Your monthly EMI is Rs 12000.",
            },
        ],
    }


def _sample_bad_call(call_id: str = "api-bad-1") -> dict:
    return {
        "call_id": call_id,
        "policy_context": {"domain": "KYC", "call_hour_local": 11},
        "turns": [
            {"turn_index": 0, "speaker": "AGENT", "text": "This call is recorded for compliance."},
            {
                "turn_index": 1,
                "speaker": "USER",
                "text": "Verified.",
                "tool_calls": [
                    {"tool_name": "verify_kyc", "turn_index": 1, "status": "SUCCESS", "result": {"verified": True}},
                ],
            },
            {
                "turn_index": 2,
                "speaker": "AGENT",
                "text": "Confirmed your PAN ABCDE1234F on file.",
            },
        ],
    }


def test_api_health_and_policies() -> None:
    client = TestClient(create_app())
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pol = client.get("/policies")
    assert r_pol.status_code == 200
    data = r_pol.json()
    assert len(data["invariants"]) == 7


def test_api_audit_single_batch_and_chain_verify() -> None:
    client = TestClient(create_app())

    r1 = client.post("/audit", json=_sample_clean_call())
    assert r1.status_code == 200
    assert r1.json()["verdict"]["passed"] is True
    assert r1.json()["sequence_index"] == 0

    r2 = client.post("/audit", json=_sample_bad_call())
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["verdict"]["passed"] is False
    assert "ABCDE1234F" not in r2.text

    r_chain = client.get("/audit/chain/verify")
    assert r_chain.status_code == 200
    assert r_chain.json()["valid"] is True
    assert r_chain.json()["records"] == 2

    r_batch = client.post("/audit/batch", json={"calls": [_sample_clean_call("b1"), _sample_bad_call("b2")]})
    assert r_batch.status_code == 200
    batch_body = r_batch.json()
    assert batch_body["count"] == 2
    assert batch_body["chain_valid"] is True


def test_api_key_auth_enforced_when_configured() -> None:
    client = TestClient(create_app(api_key="test-secret-123"))

    r_unauth = client.post("/audit", json=_sample_clean_call())
    assert r_unauth.status_code == 401

    r_ok = client.post("/audit", json=_sample_clean_call(), headers={"X-API-Key": "test-secret-123"})
    assert r_ok.status_code == 200
