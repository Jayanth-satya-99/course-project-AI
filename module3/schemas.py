"""
Module 3 Schemas — UncertaintyState, EvidenceObservation, BeliefStep, Module3Output.
Pure-stdlib dataclasses with Pydantic-v2-compatible model_dump/model_validate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dc_fields
from typing import Any, Dict, List, Optional

from module1.schemas import UncertaintyState


SOURCE_RELIABILITY_PROFILE: Dict[str, float] = {
    "internal_order_payment_db": 0.98,
    "delivery_otp_log": 0.95,
    "official_police_fir_registry": 0.95,
    "warehouse_return_qc": 0.94,
    "certified_adjuster_report": 0.92,
    "external_evidence_verifier": 0.88,
    "carrier_gps_pod": 0.85,
    "warehouse_packing_weight": 0.82,
    "merchant_checklist": 0.72,
    "submitted_photo_video_unverified": 0.45,
    "customer_verbal_claim": 0.25,
}


class _BaseSchema:
    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]):
        valid = {f.name for f in dc_fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class EvidenceObservation(_BaseSchema):
    source_type: str = "customer_verbal_claim"
    field: str = ""
    outcome: str = "unchecked"  # supports_claim | inconclusive | refutes_claim | unchecked
    metadata_tampered: bool = False
    duplicate_hash_match: bool = False
    timestamp_gap_hours: float = 0.0
    contradicts_db: bool = False
    contradicts_prior_turn: bool = False
    quality_score: float = 0.5


@dataclass
class BeliefStep(_BaseSchema):
    turn_id: int
    phase: str  # "pre_decision" | "post_tool"
    prior_fraud_prob: float
    posterior_fraud_prob: float
    eligibility_prob: float
    evidence_integrity_label: str
    evidence_reliability_score: float
    active_bn_evidence: Dict[str, str] = field(default_factory=dict)
    top_drivers: List[str] = field(default_factory=list)
    unusual_case_safeguard_applied: bool = False


@dataclass
class Module3Output(_BaseSchema):
    uncertainty_state: UncertaintyState
    eligibility_probability: float
    evidence_reliability_score: float
    fraud_similarity_score: float
    matched_fraud_case_ids: List[str] = field(default_factory=list)
    unusual_case_detected: bool = False
    unusual_case_safeguard_applied: bool = False
    uncertainty_band: str = "low_risk"  # "low_risk" | "uncertain_escalate" | "high_risk_block"
    belief_history: List[BeliefStep] = field(default_factory=list)
    factor_breakdown: Dict[str, str] = field(default_factory=dict)
