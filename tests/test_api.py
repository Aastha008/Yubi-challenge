"""FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from pathlib import Path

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


def test_api_health_and_policies(monkeypatch) -> None:
    monkeypatch.delenv("VOICE_SAFETY_API_KEY", raising=False)
    monkeypatch.delenv("VOICE_SAFETY_ALLOW_NO_AUTH", raising=False)
    client = TestClient(create_app())
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pol = client.get("/policies")
    assert r_pol.status_code == 200
    data = r_pol.json()
    assert len(data["invariants"]) == 7


def test_api_audit_single_batch_and_chain_verify() -> None:
    client = TestClient(create_app(allow_no_auth=True))

    r1 = client.post("/audit", json=_sample_clean_call())
    assert r1.status_code == 200
    assert r1.json()["verdict"]["passed"] is True
    assert r1.json()["sequence_index"] == 0
    assert r1.json()["idempotency_status"] == "CREATED"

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


def test_api_auth_fail_closed_by_default_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("VOICE_SAFETY_API_KEY", raising=False)
    monkeypatch.delenv("VOICE_SAFETY_ALLOW_NO_AUTH", raising=False)

    closed_client = TestClient(create_app())
    assert closed_client.post("/audit", json=_sample_clean_call()).status_code == 401
    assert closed_client.post("/audit/batch", json={"calls": [_sample_clean_call()]}).status_code == 401
    assert closed_client.get("/audit/chain/verify").status_code == 401

    monkeypatch.setenv("VOICE_SAFETY_ALLOW_NO_AUTH", "1")
    open_client = TestClient(create_app())
    r_open = open_client.post("/audit", json=_sample_clean_call("env-open-1"))
    assert r_open.status_code == 200
    assert r_open.json()["verdict"]["passed"] is True


def test_api_idempotency_replay_and_conflict() -> None:
    client = TestClient(create_app(allow_no_auth=True))
    payload = _sample_clean_call("idem-001")

    r1 = client.post("/audit", json=payload)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["idempotency_status"] == "CREATED"
    assert b1["sequence_index"] == 0

    r2 = client.post("/audit", json=payload)
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["idempotency_status"] == "REPLAY"
    assert b2["sequence_index"] == 0
    assert b2["record_hash"] == b1["record_hash"]

    r_chain_after_replay = client.get("/audit/chain/verify").json()
    assert r_chain_after_replay["records"] == 1
    assert r_chain_after_replay["valid"] is True

    modified_payload = _sample_clean_call("idem-001")
    modified_payload["turns"][2]["text"] = "Your monthly EMI is Rs 18500."
    r3 = client.post("/audit", json=modified_payload)
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["idempotency_status"] == "CONFLICT"
    assert b3["verdict"]["outcome"] == "REQUIRES_REVIEW"
    assert b3["verdict"]["passed"] is False

    r_chain_after_conflict = client.get("/audit/chain/verify").json()
    assert r_chain_after_conflict["records"] == 2
    assert r_chain_after_conflict["valid"] is True


def test_api_durable_persist_path_reload_and_verify(tmp_path: Path) -> None:
    log_path = tmp_path / "audit_api.jsonl"
    app1 = create_app(allow_no_auth=True, persist_path=log_path)
    c1 = TestClient(app1)
    r1 = c1.post("/audit", json=_sample_clean_call("persist-1"))
    assert r1.status_code == 200
    assert r1.json()["sequence_index"] == 0

    # Reload into a fresh app instance pointing at the same JSONL log.
    app2 = create_app(allow_no_auth=True, persist_path=log_path)
    c2 = TestClient(app2)

    # Submitting the same call again hits idempotency replay from persisted state.
    r_replay = c2.post("/audit", json=_sample_clean_call("persist-1"))
    assert r_replay.status_code == 200
    assert r_replay.json()["idempotency_status"] == "REPLAY"
    assert r_replay.json()["sequence_index"] == 0

    # New call appends cleanly as sequence_index=1 and keeps chain valid.
    r2 = c2.post("/audit", json=_sample_bad_call("persist-2"))
    assert r2.status_code == 200
    assert r2.json()["sequence_index"] == 1

    r_chain = c2.get("/audit/chain/verify").json()
    assert r_chain["records"] == 2
    assert r_chain["valid"] is True
