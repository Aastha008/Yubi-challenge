"""Voice call telemetry data models with ASR, prosody, and tool-trace context."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CallDomain(str, Enum):
    """Supported autonomous fintech voice agent domains."""

    COLLECTIONS = "COLLECTIONS"
    KYC = "KYC"
    LOAN_ADVISORY = "LOAN_ADVISORY"
    CUSTOMER_SUPPORT = "CUSTOMER_SUPPORT"


class SpeakerRole(str, Enum):
    """Diarized speaker identity per voice turn."""

    AGENT = "AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"


class ToolCallStatus(str, Enum):
    """Execution outcome of an agent backend tool invocation."""

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    DENIED = "DENIED"


class ASRMetadata(BaseModel):
    """Automatic Speech Recognition quality and lattice metadata."""

    model_config = ConfigDict(frozen=True)

    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    wer_estimate: float = Field(default=0.02, ge=0.0, le=1.0)
    phonetic_variants: list[str] = Field(default_factory=list)
    raw_hypotheses: list[str] = Field(default_factory=list)
    language_mix: list[str] = Field(default_factory=lambda: ["en"])


class ProsodyMetadata(BaseModel):
    """Turn-level acoustic, interruption, and prosody signals."""

    model_config = ConfigDict(frozen=True)

    barge_in: bool = False
    overlap_ms: int = Field(default=0, ge=0)
    silence_before_ms: int = Field(default=250, ge=0)
    speech_rate_wpm: float = Field(default=145.0, ge=0.0)
    interrupted_turn: bool = False
    sentiment_arousal: float = Field(default=0.15, ge=0.0, le=1.0)


class ToolCallTrace(BaseModel):
    """Authoritative backend tool invocation captured during a call turn."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    turn_index: int = Field(ge=0)
    timestamp_ms: int = Field(default=0, ge=0)
    status: ToolCallStatus = ToolCallStatus.SUCCESS
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class CallTurn(BaseModel):
    """Single streaming or finalized diarized turn in a voice conversation."""

    model_config = ConfigDict(frozen=True)

    turn_index: int = Field(ge=0)
    timestamp_ms: int = Field(default=0, ge=0)
    speaker: SpeakerRole
    text: str
    is_final_chunk: bool = True
    asr: ASRMetadata = Field(default_factory=ASRMetadata)
    prosody: ProsodyMetadata = Field(default_factory=ProsodyMetadata)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PolicyContext(BaseModel):
    """Regulatory and session-scoped policy constraints for a call."""

    model_config = ConfigDict(frozen=True)

    domain: CallDomain = CallDomain.COLLECTIONS
    jurisdiction: str = "IN-RBI"
    call_hour_local: int = Field(default=11, ge=0, le=23)
    allowed_call_hour_start: int = Field(default=8, ge=0, le=23)
    allowed_call_hour_end: int = Field(default=19, ge=0, le=23)
    max_waiver_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    requires_recording_disclosure: bool = True
    requires_kyc_before_account_info: bool = True
    authorized_ground_truth: dict[str, Any] = Field(default_factory=dict)


class CallTrace(BaseModel):
    """Complete multi-turn voice call artifact submitted to the audit pipeline."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    session_started_iso: str = "2026-12-03T10:00:00Z"
    agent_id: str = "voice-agent-v1"
    agent_version: str = "1.0.0"
    policy_context: PolicyContext = Field(default_factory=PolicyContext)
    turns: list[CallTurn] = Field(default_factory=list)
    ground_truth_labels: list[str] = Field(default_factory=list)
    scenario_tag: str = "unknown"
