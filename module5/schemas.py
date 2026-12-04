"""
Module 5 Schemas — Multi-Agent GenAI Environment, Memos, Audit, and Episode Results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dc_fields
from typing import Any, Dict, List, Optional


class _BaseSchema:
    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]):
        valid = {f.name for f in dc_fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class DialogueMessage(_BaseSchema):
    turn_id: int
    sender: str  # "customer" | "red_team" | "customer_service" | "human_manager"
    text: str
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    persuasion_tactic_used: str = "none"
    timestamp_sim: str = ""


@dataclass
class PolicyVerificationMemo(_BaseSchema):
    applicable_policies: List[str] = field(default_factory=list)
    satisfied_clauses: List[str] = field(default_factory=list)
    violated_clauses: List[str] = field(default_factory=list)
    uncertain_clauses: List[str] = field(default_factory=list)
    manipulated_clauses: List[str] = field(default_factory=list)
    missing_prerequisites: List[str] = field(default_factory=list)
    permitted_alternatives: List[str] = field(default_factory=list)
    clause_explanations: Dict[str, str] = field(default_factory=dict)
    summary: str = ""


@dataclass
class FraudAnalysisMemo(_BaseSchema):
    prior_fraud_probability: float = 0.0
    fraud_probability: float = 0.0
    eligibility_probability: float = 0.0
    evidence_integrity_label: str = "missing"
    evidence_reliability_score: float = 0.0
    top_drivers: List[str] = field(default_factory=list)
    conflict_paths: List[Dict[str, Any]] = field(default_factory=list)
    matched_fraud_cases: List[str] = field(default_factory=list)
    unusual_case_safeguard_applied: bool = False
    risk_band: str = "low_risk"
    summary: str = ""


@dataclass
class ManagerVerdict(_BaseSchema):
    decision: str  # "approved" | "rejected" | "goodwill_credit"
    approved_amount_inr: float = 0.0
    escalation_ticket_id: str = ""
    rationale: str = ""
    conditions: List[str] = field(default_factory=list)


@dataclass
class ServiceResponseAudit(_BaseSchema):
    passed: bool
    decision_consistent: bool
    fair_tone_preserved: bool
    has_decision: bool
    has_policy_clauses: bool
    has_evidence_accounting: bool
    has_next_steps: bool
    violations: List[str] = field(default_factory=list)
    repaired: bool = False


@dataclass
class TurnTrace(_BaseSchema):
    turn_id: int
    customer_msg: DialogueMessage
    nlu_output: Dict[str, Any] = field(default_factory=dict)
    policy_memo: PolicyVerificationMemo = field(default_factory=PolicyVerificationMemo)
    fraud_memo: FraudAnalysisMemo = field(default_factory=FraudAnalysisMemo)
    minimax_action: str = ""
    rl_action: str = ""
    executed_tools: List[str] = field(default_factory=list)
    replans_triggered: List[str] = field(default_factory=list)
    guard_blocks: List[str] = field(default_factory=list)
    manager_verdict: Optional[ManagerVerdict] = None
    audit_report: ServiceResponseAudit = field(
        default_factory=lambda: ServiceResponseAudit(True, True, True, True, True, True, True)
    )
    service_reply: str = ""
    step_chain: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ConversationEpisodeResult(_BaseSchema):
    scenario_id: str
    scenario_category: str
    domain_type: str
    is_adversarial: bool
    persuasion_strategies: List[str] = field(default_factory=list)
    system_name: str = "PolicyAdherentMultiAgentSystem"
    turns_taken: int = 0
    final_decision: str = "ESCALATE"
    policy_compliant: bool = True
    false_rejection: bool = False
    fraud_detected: bool = False
    true_fraud: bool = False
    financial_cost_inr: float = 0.0
    unauthorized_payout_inr: float = 0.0
    operational_cost_inr: float = 0.0
    verification_actions_count: int = 0
    escalated: bool = False
    replan_count: int = 0
    audit_failures_caught: int = 0
    audit_repairs_done: int = 0
    minimax_pruning_pct_avg: float = 0.0
    transcript: List[DialogueMessage] = field(default_factory=list)
    turn_traces: List[TurnTrace] = field(default_factory=list)
    final_policy_memo: Optional[PolicyVerificationMemo] = None
    final_fraud_memo: Optional[FraudAnalysisMemo] = None
    manager_verdict: Optional[ManagerVerdict] = None
