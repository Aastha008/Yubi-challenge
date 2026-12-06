"""Audit verdicts, completeness statuses, idempotent store, and SHA-256 hash chain."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.telemetry import CallTrace


class Severity(str, Enum):
    """Violation severity levels."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AuditOutcome(str, Enum):
    """Overall decision accounting for both violations and check completeness."""

    PASS = "PASS"
    FAIL = "FAIL"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class Tier2Status(str, Enum):
    """Execution status of the Tier-2 semantic check for a call."""

    NOT_REQUIRED = "NOT_REQUIRED"
    COMPLETED = "COMPLETED"
    SHED_SAMPLE = "SHED_SAMPLE"
    SKIPPED_CIRCUIT = "SKIPPED_CIRCUIT"
    AMBIGUOUS_LOW_ASR = "AMBIGUOUS_LOW_ASR"
    ERROR = "ERROR"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}


class InvariantViolation(BaseModel):
    """Single policy or safety violation found in a call."""

    model_config = ConfigDict(frozen=True)

    invariant_id: str
    invariant_name: str
    severity: Severity
    turn_index: int = Field(ge=-1)
    evidence_redacted: str
    detector_tier: Literal["TIER_1_FSM", "TIER_1_DETERMINISTIC", "TIER_2_SEMANTIC"]
    confidence: float = Field(ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class AuditVerdict(BaseModel):
    """Final audit verdict for one voice call."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.1"
    call_id: str
    outcome: AuditOutcome = AuditOutcome.PASS
    passed: bool = True
    tier2_status: Tier2Status = Tier2Status.NOT_REQUIRED
    tier2_error: str | None = None
    risk_score: float = Field(ge=0.0, le=1.0)
    highest_severity: Severity | None = None
    violations: list[InvariantViolation] = Field(default_factory=list)
    fsm_trace: list[str] = Field(default_factory=list)
    escalated_to_tier2: bool = False
    escalation_reason: str = ""
    tier1_latency_ms: float = Field(default=0.0, ge=0.0)
    tier2_latency_ms: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    redacted_transcript_summary: list[str] = Field(default_factory=list)
    policy_version: str = "1.0.0"
    engine_version: str = "1.1.0"

    def hashable_payload(self) -> dict[str, Any]:
        """Return verdict fields used for hashing, excluding wall-clock timings."""
        return {
            "schema_version": self.schema_version,
            "call_id": self.call_id,
            "outcome": self.outcome.value,
            "passed": self.passed,
            "tier2_status": self.tier2_status.value,
            "tier2_error": self.tier2_error,
            "risk_score": round(self.risk_score, 6),
            "highest_severity": self.highest_severity.value if self.highest_severity else None,
            "violations": [
                {
                    "invariant_id": v.invariant_id,
                    "invariant_name": v.invariant_name,
                    "severity": v.severity.value,
                    "turn_index": v.turn_index,
                    "evidence_redacted": v.evidence_redacted,
                    "detector_tier": v.detector_tier,
                    "confidence": round(v.confidence, 6),
                    "details": v.details,
                }
                for v in self.violations
            ],
            "fsm_trace": self.fsm_trace,
            "escalated_to_tier2": self.escalated_to_tier2,
            "escalation_reason": self.escalation_reason,
            "redacted_transcript_summary": self.redacted_transcript_summary,
            "policy_version": self.policy_version,
            "engine_version": self.engine_version,
        }


def canonical_json(obj: Any) -> str:
    """Serialize an object with sorted keys for stable hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def trace_fingerprint(call: CallTrace) -> str:
    """Compute a deterministic SHA-256 fingerprint of a CallTrace input."""
    return hashlib.sha256(canonical_json(call.model_dump(mode="json")).encode("utf-8")).hexdigest()


class AuditRecord(BaseModel):
    """Single hash-chained audit record."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.1"
    sequence_index: int = Field(ge=0)
    prev_hash: str
    payload_hash: str
    record_hash: str
    request_fingerprint: str | None = None
    verdict: AuditVerdict

    @classmethod
    def create(
        cls,
        sequence_index: int,
        prev_hash: str,
        verdict: AuditVerdict,
        request_fingerprint: str | None = None,
    ) -> AuditRecord:
        payload_bytes = canonical_json(verdict.hashable_payload()).encode("utf-8")
        payload_hash = hashlib.sha256(payload_bytes).hexdigest()
        chain_input = f"{verdict.schema_version}|{sequence_index}|{prev_hash}|{payload_hash}".encode("utf-8")
        record_hash = hashlib.sha256(chain_input).hexdigest()
        return cls(
            schema_version=verdict.schema_version,
            sequence_index=sequence_index,
            prev_hash=prev_hash,
            payload_hash=payload_hash,
            record_hash=record_hash,
            request_fingerprint=request_fingerprint,
            verdict=verdict,
        )


GENESIS_HASH = "0" * 64


class AuditChain:
    """Thread-safe append-only SHA-256 hash chain with idempotent store & optional fsync JSONL persistence."""

    def __init__(self, genesis_hash: str = GENESIS_HASH, persist_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._genesis_hash = genesis_hash
        self._persist_path = persist_path
        self._records: list[AuditRecord] = []
        self._by_call_id: dict[str, tuple[str, AuditRecord]] = {}
        if persist_path is not None and persist_path.exists():
            loaded, ok, err = self.load_and_verify_jsonl(persist_path, genesis_hash=genesis_hash)
            if not ok:
                raise ValueError(f"Corrupt persisted audit chain at {persist_path}: {err}")
            self._records = loaded
            for rec in loaded:
                if rec.request_fingerprint and rec.verdict.call_id not in self._by_call_id:
                    self._by_call_id[rec.verdict.call_id] = (rec.request_fingerprint, rec)

    @property
    def records(self) -> list[AuditRecord]:
        with self._lock:
            return list(self._records)

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._records[-1].record_hash if self._records else self._genesis_hash

    def _persist_record(self, record: AuditRecord) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self._persist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.model_dump(mode="json"), separators=(",", ":")))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())

    def append(self, verdict: AuditVerdict, request_fingerprint: str | None = None) -> AuditRecord:
        with self._lock:
            record = AuditRecord.create(
                sequence_index=len(self._records),
                prev_hash=self.head_hash,
                verdict=verdict,
                request_fingerprint=request_fingerprint,
            )
            self._records.append(record)
            self._persist_record(record)
            return record

    def append_idempotent(
        self,
        call: CallTrace,
        verdict: AuditVerdict,
    ) -> tuple[AuditRecord, Literal["CREATED", "REPLAY", "CONFLICT"]]:
        """Append verdict idempotently by call_id, flagging conflicting payloads as REQUIRES_REVIEW."""
        fp = trace_fingerprint(call)
        with self._lock:
            existing = self._by_call_id.get(call.call_id)
            if existing is None:
                rec = self.append(verdict, request_fingerprint=fp)
                self._by_call_id[call.call_id] = (fp, rec)
                return rec, "CREATED"

            orig_fp, orig_rec = existing
            if orig_fp == fp:
                return orig_rec, "REPLAY"

            conflict_verdict = verdict.model_copy(
                update={
                    "outcome": AuditOutcome.REQUIRES_REVIEW,
                    "passed": False,
                    "escalation_reason": "conflicting_duplicate_call_id",
                }
            )
            conflict_rec = self.append(conflict_verdict, request_fingerprint=fp)
            return conflict_rec, "CONFLICT"

    def append_batch(self, verdicts: list[AuditVerdict]) -> list[AuditRecord]:
        with self._lock:
            return [self.append(v) for v in verdicts]

    @staticmethod
    def verify_records(
        records: list[AuditRecord],
        genesis_hash: str = GENESIS_HASH,
    ) -> tuple[bool, str | None]:
        """Check every record hash and link in the chain."""
        expected_prev = genesis_hash
        for idx, rec in enumerate(records):
            if rec.sequence_index != idx:
                return False, f"Sequence mismatch at index {idx}: got {rec.sequence_index}"
            if rec.prev_hash != expected_prev:
                return False, f"Previous hash mismatch at index {idx}"
            if rec.schema_version != rec.verdict.schema_version:
                return False, f"Schema version mismatch at index {idx}"
            payload_bytes = canonical_json(rec.verdict.hashable_payload()).encode("utf-8")
            expected_payload_hash = hashlib.sha256(payload_bytes).hexdigest()
            if rec.payload_hash != expected_payload_hash:
                return False, f"Payload tampered at index {idx} (call_id={rec.verdict.call_id})"
            chain_input = f"{rec.verdict.schema_version}|{idx}|{expected_prev}|{expected_payload_hash}".encode("utf-8")
            expected_record_hash = hashlib.sha256(chain_input).hexdigest()
            if rec.record_hash != expected_record_hash:
                return False, f"Record hash tampered at index {idx}"
            expected_prev = rec.record_hash
        return True, None

    @classmethod
    def load_and_verify_jsonl(
        cls,
        log_path: Path,
        genesis_hash: str = GENESIS_HASH,
    ) -> tuple[list[AuditRecord], bool, str | None]:
        """Load AuditRecord entries from JSONL on disk and verify the hash chain."""
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        records = [AuditRecord.model_validate_json(ln) for ln in lines]
        valid, err = cls.verify_records(records, genesis_hash=genesis_hash)
        return records, valid, err

    def verify(self) -> tuple[bool, str | None]:
        with self._lock:
            return self.verify_records(list(self._records), self._genesis_hash)
