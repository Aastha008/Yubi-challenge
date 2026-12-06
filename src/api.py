"""FastAPI wrapper exposing the two-tier voice audit pipeline over HTTP."""

from __future__ import annotations

import os
import threading
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from src import __version__ as ENGINE_VERSION
from src.invariants.compiler import CompiledPolicy
from src.models.audit import AuditChain, AuditVerdict
from src.models.telemetry import CallTrace
from src.pipeline.engine import AuditPipeline


class BatchAuditRequest(BaseModel):
    """Batch request bounded to keep single HTTP payloads predictable."""

    calls: list[CallTrace] = Field(min_length=1, max_length=500)


class SingleAuditResponse(BaseModel):
    verdict: AuditVerdict
    sequence_index: int
    payload_hash: str
    record_hash: str


class BatchAuditResponse(BaseModel):
    count: int
    chain_valid: bool
    chain_head_hash: str
    tier2_metrics: dict[str, int | float]
    verdicts: list[AuditVerdict]


def create_app(
    policy: CompiledPolicy | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Build a FastAPI application backed by a shared AuditPipeline and AuditChain."""
    app = FastAPI(
        title="Yubi Voice Safety Auditor",
        version=ENGINE_VERSION,
        description="Two-tier voice agent safety and compliance verification API.",
    )
    pipeline = AuditPipeline(policy=policy)
    chain = AuditChain()
    chain_lock = threading.Lock()
    expected_key = api_key if api_key is not None else os.getenv("VOICE_SAFETY_API_KEY", "").strip()

    def _check_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if expected_key and x_api_key != expected_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "policy_version": pipeline.policy.policy_version,
            "engine_version": ENGINE_VERSION,
        }

    @app.get("/policies")
    def list_policies() -> dict[str, Any]:
        return {
            "policy_name": pipeline.policy.policy_name,
            "policy_version": pipeline.policy.policy_version,
            "states": list(pipeline.policy.fsm.states),
            "invariants": [
                {
                    "id": rule.id,
                    "name": rule.name,
                    "severity": rule.severity.value,
                    "enabled": rule.enabled,
                    "ltl_formula": rule.ltl_formula,
                }
                for rule in pipeline.policy.invariants_by_id.values()
            ],
        }

    @app.post("/audit", response_model=SingleAuditResponse, dependencies=[Depends(_check_api_key)])
    def audit_single(call: CallTrace) -> SingleAuditResponse:
        verdict = pipeline.audit_call(call)
        with chain_lock:
            record = chain.append(verdict)
        return SingleAuditResponse(
            verdict=verdict,
            sequence_index=record.sequence_index,
            payload_hash=record.payload_hash,
            record_hash=record.record_hash,
        )

    @app.post("/audit/batch", response_model=BatchAuditResponse, dependencies=[Depends(_check_api_key)])
    async def audit_batch(req: BatchAuditRequest) -> BatchAuditResponse:
        out = await pipeline.audit_batch_async(req.calls)
        return BatchAuditResponse(
            count=len(out.verdicts),
            chain_valid=out.chain_valid,
            chain_head_hash=out.audit_chain.head_hash,
            tier2_metrics=out.tier2_metrics.to_dict(),
            verdicts=out.verdicts,
        )

    @app.get("/audit/chain/verify")
    def verify_chain() -> dict[str, Any]:
        with chain_lock:
            valid, err = chain.verify()
            count = len(chain.records)
            head = chain.head_hash
        return {
            "valid": valid,
            "records": count,
            "head_hash": head,
            "error": err,
        }

    return app


app = create_app()
