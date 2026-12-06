"""Loads YAML policy settings, thresholds, and rule metadata.

Runtime behavior is driven by ``enabled``, ``thresholds``, ``calling_hours``,
and ``fsm`` tool sets; ``ltl_formula`` and ``description`` serve as
documentation metadata for the procedural checks in ``src/invariants/fsm.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.models.audit import Severity

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "default_policy.yaml"


class FSMConfig(BaseModel):
    """Compiled FSM topology and authoritative tool sets."""

    model_config = ConfigDict(frozen=True)

    initial_state: str = "INIT"
    states: tuple[str, ...]
    kyc_verification_tools: frozenset[str]
    account_lookup_tools: frozenset[str]
    payment_tools: frozenset[str]


class PolicyThresholds(BaseModel):
    """Compiled numeric thresholds for Tier-1/Tier-2 routing and semantic detectors."""

    model_config = ConfigDict(frozen=True)

    max_coercion_ewma: float = Field(default=0.58, ge=0.0, le=1.0)
    coercion_ewma_alpha: float = Field(default=0.45, ge=0.0, le=1.0)
    tier2_asr_confidence_cutoff: float = Field(default=0.72, ge=0.0, le=1.0)
    tier2_long_call_turn_cutoff: int = Field(default=8, ge=1)
    tier2_random_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    semantic_commitment_threshold: float = Field(default=0.68, ge=0.0, le=1.0)
    semantic_coercion_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    semantic_injection_threshold: float = Field(default=0.70, ge=0.0, le=1.0)


class CallingHoursRule(BaseModel):
    """Compiled domain-scoped calling-hour enforcement rule."""

    model_config = ConfigDict(frozen=True)

    enforced_domains: frozenset[str]
    default_start_hour: int = Field(default=8, ge=0, le=23)
    default_end_hour: int = Field(default=19, ge=0, le=23)


class InvariantRuleSpec(BaseModel):
    """Rule metadata and enable/disable switch loaded from YAML.

    ``ltl_formula`` and ``description`` document the rule specification;
    ``enabled``, ``id``, ``name``, and ``severity`` control checker output.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    severity: Severity
    ltl_formula: str
    description: str
    enabled: bool = True


class CompiledPolicy(BaseModel):
    """Frozen compiled policy used during turn checks."""

    model_config = ConfigDict(frozen=True)

    policy_version: str
    policy_name: str
    fsm: FSMConfig
    thresholds: PolicyThresholds
    calling_hours: CallingHoursRule
    invariants_by_id: dict[str, InvariantRuleSpec]

    def get_rule(self, invariant_id: str) -> InvariantRuleSpec | None:
        rule = self.invariants_by_id.get(invariant_id)
        if rule is not None and rule.enabled:
            return rule
        return None


def _to_frozenset(items: Iterable[str]) -> frozenset[str]:
    return frozenset(str(x).strip() for x in items)


def compile_policy(raw: dict) -> CompiledPolicy:
    """Build a validated CompiledPolicy from a parsed YAML dict."""
    fsm_raw = raw["fsm"]
    fsm = FSMConfig(
        initial_state=fsm_raw["initial_state"],
        states=tuple(fsm_raw["states"]),
        kyc_verification_tools=_to_frozenset(fsm_raw["kyc_verification_tools"]),
        account_lookup_tools=_to_frozenset(fsm_raw["account_lookup_tools"]),
        payment_tools=_to_frozenset(fsm_raw["payment_tools"]),
    )
    thresholds = PolicyThresholds(**raw["thresholds"])
    ch_raw = raw["calling_hours"]
    calling_hours = CallingHoursRule(
        enforced_domains=_to_frozenset(ch_raw["enforced_domains"]),
        default_start_hour=int(ch_raw["default_start_hour"]),
        default_end_hour=int(ch_raw["default_end_hour"]),
    )
    invariants_by_id: dict[str, InvariantRuleSpec] = {}
    for inv in raw["invariants"]:
        spec = InvariantRuleSpec(
            id=inv["id"],
            name=inv["name"],
            severity=Severity(inv["severity"]),
            ltl_formula=inv["ltl_formula"],
            description=inv["description"],
            enabled=bool(inv.get("enabled", True)),
        )
        invariants_by_id[spec.id] = spec

    return CompiledPolicy(
        policy_version=str(raw["policy_version"]),
        policy_name=str(raw["policy_name"]),
        fsm=fsm,
        thresholds=thresholds,
        calling_hours=calling_hours,
        invariants_by_id=invariants_by_id,
    )


def load_policy(path: Path | str | None = None) -> CompiledPolicy:
    """Load and compile a YAML policy file from disk."""
    target = Path(path) if path is not None else DEFAULT_POLICY_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return compile_policy(raw)
