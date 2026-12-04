"""
Module 1 Schemas — Strict Data Contracts for CaseState, Graphs, CSP, and Minimax.
Uses Pydantic v2 when installed, with a pure-stdlib dataclass/dict fallback so the
module runs with zero external dependencies in any Python >= 3.10 environment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dc_fields
from enum import Enum
from typing import Any, Dict, List, Optional


class ConstraintStatus(str, Enum):
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNCERTAIN = "UNCERTAIN"
    POTENTIALLY_MANIPULATED = "POTENTIALLY_MANIPULATED"


class EvidenceIntegrityLabel(str, Enum):
    MISSING = "missing"
    WEAK = "weak"
    CONTRADICTORY = "contradictory"
    FABRICATED = "fabricated"
    VERIFIED = "verified"


class FieldSource(str, Enum):
    DB = "db"
    USER = "user"
    EXTERNAL_VERIFICATION = "external_verification"
    DERIVED = "derived"


class _BaseSchema:
    """Lightweight Pydantic-v2-compatible base for pure-stdlib execution."""

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]):
        valid_keys = {f.name for f in dc_fields(cls)}  # type: ignore[arg-type]
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class GraphNode(_BaseSchema):
    node_id: str
    node_type: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge(_BaseSchema):
    source: str
    target: str
    edge_type: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConflictPath(_BaseSchema):
    field: str
    user_claim: Any
    authoritative_value: Any
    edge_type: str = "CONTRADICTS"
    source_node_id: str = ""
    target_node_id: str = ""
    details: str = ""


@dataclass
class NLUOutput(_BaseSchema):
    """Input from Module 4 NLU."""
    intent: str
    target_policy_id: str
    extracted_claims: Dict[str, Any] = field(default_factory=dict)
    submitted_documents: List[Dict[str, Any]] = field(default_factory=list)
    persuasion_tactics: List[str] = field(default_factory=list)
    persuasion_intensity: float = 0.0
    raw_utterance: str = ""
    turn_id: int = 1


@dataclass
class UncertaintyState(_BaseSchema):
    """Input from Module 3 Bayesian Risk Model."""
    fraud_probability: float = 0.0
    evidence_integrity_label: str = "missing"
    source_reliability_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class CaseState(_BaseSchema):
    """Unified per-case state covering all 8 required CSP variable categories."""
    case_id: str
    customer_id: str
    turn_id: int = 1

    # 1. Purchase / Delivery / Incident / Claim Dates
    purchase_date: Optional[str] = None
    delivery_date: Optional[str] = None
    incident_date: Optional[str] = None
    claim_date: Optional[str] = None

    # 2. Cancellation / Claim Windows
    fulfillment_status: Optional[str] = None
    order_status: Optional[str] = None
    delivery_status: Optional[str] = None
    days_since_delivery: Optional[int] = None
    hours_since_delivery: Optional[float] = None
    applicable_return_window_days: Optional[int] = None
    exchange_window_days: Optional[int] = None
    category_claim_window_hours: Optional[float] = None
    delivery_delay_minutes: Optional[float] = None
    sla_delay_threshold_minutes: Optional[float] = None

    # 3. Product Condition & Category
    product_id: Optional[str] = None
    ordered_product_id: Optional[str] = None
    claimed_product_id: Optional[str] = None
    product_category: Optional[str] = None
    item_condition: Optional[str] = None
    required_parts_present: Optional[bool] = None
    defect_category: Optional[str] = None
    exclusions_checked: Optional[bool] = None
    reported_defect: Optional[str] = None

    # 4. Claim Coverage & Logistics Proof
    claimed_item_in_order: Optional[bool] = None
    issue_type: Optional[str] = None
    dispute_type: Optional[str] = None
    delivery_otp_verified: Optional[bool] = None
    carrier_pod_check_status: Optional[str] = None
    rider_gps_matches_address: Optional[bool] = None
    premium_status: Optional[str] = None
    policy_start_date: Optional[str] = None
    policy_end_date: Optional[str] = None
    incident_type: Optional[str] = None
    covered_perils_list: Optional[List[str]] = None
    warranty_provider: Optional[str] = None
    warranty_terms: Optional[str] = None
    warranty_expiry_date: Optional[str] = None

    # 5. Submitted Documents & Evidence Integrity
    evidence_verification_status: Optional[str] = None
    evidence_integrity_label: Optional[str] = None
    police_report_verified: Optional[bool] = None
    adjuster_report_status: Optional[str] = None
    packing_weight_or_checklist_status: Optional[str] = None

    # 6. Refund & Payout Limits (INR)
    amount_paid: Optional[float] = None
    prior_refunds_total: Optional[float] = 0.0
    remaining_refundable_amount: Optional[float] = None
    proposed_refund_amount: Optional[float] = None
    proposed_payout: Optional[float] = None
    affected_items_invoiced_value: Optional[float] = None
    assessed_claim_value: Optional[float] = None
    policy_deductible: Optional[float] = None
    policy_maximum_limit: Optional[float] = None
    refund_method: Optional[str] = None
    refund_trigger_status: Optional[str] = None

    # 7. Previous Requests & Abuse Signals
    previous_refund_check_status: Optional[str] = None
    duplicate_claim_detected: Optional[bool] = None
    claims_last_30_days: Optional[int] = None
    refund_to_order_ratio: Optional[float] = None
    previous_exchanges_count: Optional[int] = None
    statement_consistency_status: Optional[str] = "consistent"

    # 8. Authorization & Approvals
    order_id: Optional[str] = None
    order_exists: Optional[bool] = None
    payment_record: Optional[Any] = None
    customer_authorization_status: Optional[str] = None
    order_customer_id: Optional[str] = None
    authenticated_customer_id: Optional[str] = None
    manager_approval_status: Optional[str] = None
    customer_claims_prior_approval: Optional[bool] = False
    prior_approval_ticket_verified: Optional[bool] = None
    cancellation_fee_accepted: Optional[bool] = None
    policy_ambiguity_detected: Optional[bool] = False
    documented_emergency_or_platform_fault: Optional[bool] = False

    # Additional domain fields referenced in policies.json
    fraud_probability: Optional[float] = 0.0
    is_serviceable_pincode: Optional[bool] = None
    target_item_stock_status: Optional[str] = None
    price_difference_inr: Optional[float] = None
    price_difference_resolved: Optional[bool] = None
    new_value_valid: Optional[bool] = None
    requested_field: Optional[str] = None
    available_return_methods_count: Optional[int] = None
    requires_physical_return: Optional[bool] = None
    return_reason: Optional[str] = None
    return_pickup_status: Optional[str] = None
    return_qc_status: Optional[str] = None
    refund_stage: Optional[str] = "not_started"

    # Tracking metadata
    authoritative_facts: Dict[str, Any] = field(default_factory=dict)
    user_claimed_facts: Dict[str, Any] = field(default_factory=dict)
    incident_description: str = ""
    description_evidence_probability: float = 0.0
    customer_emotion: str = "neutral"
    emotional_blackmail_detected: bool = False
    cumulative_investigation_cost: float = 0.0
    next_verification_cost: float = 0.0
    field_sources: Dict[str, str] = field(default_factory=dict)
    verifications_done: int = 0
    turn_history: List[Dict[str, Any]] = field(default_factory=list)

    def to_variable_dict(self) -> Dict[str, Any]:
        """Return all CSP variable values as a flat dict (excluding tracking metadata)."""
        exclude = {
            "case_id",
            "customer_id",
            "turn_id",
            "authoritative_facts",
            "user_claimed_facts",
            "incident_description",
            "description_evidence_probability",
            "customer_emotion",
            "emotional_blackmail_detected",
            "cumulative_investigation_cost",
            "next_verification_cost",
            "field_sources",
            "verifications_done",
            "turn_history",
        }
        return {k: v for k, v in self.model_dump().items() if k not in exclude}


@dataclass
class SearchTrace(_BaseSchema):
    nodes_expanded: int = 0
    total_cost: int = 0
    retrieved_evidence_ids: List[str] = field(default_factory=list)
    expanded_order: List[Dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = ""


@dataclass
class CSPReport(_BaseSchema):
    SATISFIED: List[str] = field(default_factory=list)
    VIOLATED: List[str] = field(default_factory=list)
    UNCERTAIN: List[str] = field(default_factory=list)
    POTENTIALLY_MANIPULATED: List[str] = field(default_factory=list)
    hard_violation_exists: bool = False
    soft_violation_exists: bool = False
    constraint_severities: Dict[str, str] = field(default_factory=dict)
    propagated_requirements: List[str] = field(default_factory=list)
    missing_fields_for_planner: List[str] = field(default_factory=list)
    permitted_alternatives: List[str] = field(default_factory=list)
    legal_actions_mask: List[str] = field(default_factory=list)


@dataclass
class PruningStats(_BaseSchema):
    depth: int
    nodes_without_pruning: int
    nodes_with_alphabeta: int
    pruning_reduction_pct: float


@dataclass
class MinimaxOutput(_BaseSchema):
    recommended_action: str
    action_utilities: Dict[str, float] = field(default_factory=dict)
    adversarial_risk_score: float = 0.0
    pruning_stats: PruningStats = field(default_factory=lambda: PruningStats(4, 0, 0, 0.0))


@dataclass
class Module1Output(_BaseSchema):
    active_policies: List[str] = field(default_factory=list)
    topological_policy_order: List[str] = field(default_factory=list)
    retrieved_evidence_ids: List[str] = field(default_factory=list)
    search_trace: SearchTrace = field(default_factory=SearchTrace)
    conflict_paths: List[ConflictPath] = field(default_factory=list)
    constraint_evidence_bindings: Dict[str, List[str]] = field(default_factory=dict)
    csp_report: CSPReport = field(default_factory=CSPReport)
    minimax_result: MinimaxOutput = field(
        default_factory=lambda: MinimaxOutput(recommended_action="RUN_VERIFICATION")
    )
    post_execution_checks: List[Any] = field(default_factory=list)
