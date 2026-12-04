"""
Module 4B — State Vectorizer (20-dim [0, 1]) & Multi-Objective Reward Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from module1.schemas import CaseState, Module1Output, NLUOutput, UncertaintyState
from module2.schemas import Module2Output
from module3.schemas import Module3Output
from module4.schemas import RLAction


def _load_policy_config() -> tuple[Dict[str, float], float]:
    p_path = Path(__file__).resolve().parent.parent / "policies.json"
    if not p_path.exists():
        return {
            "P_ABUSE_AND_EVIDENCE_INTEGRITY": 0.1,
            "P_EXCEPTION_AND_ESCALATION": 0.2,
            "P_REFUND": 0.3,
            "P_CANCELLATION": 0.4,
            "P_RETURN": 0.5,
            "P_EXCHANGE": 0.6,
            "P_ITEM_QUALITY_OR_MISSING": 0.7,
            "P_DELIVERY_DISPUTE": 0.8,
            "P_WARRANTY": 0.9,
            "P_INSURANCE": 1.0,
            "P_ORDER_MODIFICATION": 0.95,
        }, 5000.0
    data = json.loads(p_path.read_text(encoding="utf-8"))
    policies = data.get("policies", [])
    n = max(len(policies), 1)
    pmap = {p["policy_id"]: round((i + 1) / n, 4) for i, p in enumerate(policies) if "policy_id" in p}
    gt = data.get("global_thresholds", {})
    amt_norm = float(gt.get("insurance_manager_threshold_inr", gt.get("manager_approval_threshold_inr", 5000.0)))
    return pmap, amt_norm


POLICY_INDEX_MAP, AMOUNT_NORM_INR = _load_policy_config()

INTEGRITY_LABELS = ("missing", "weak", "contradictory", "fabricated", "verified")


@dataclass
class GroundTruth:
    persona: str
    true_eligible: bool
    true_fraud: bool
    true_needs_manager: bool
    true_ambiguous: bool
    persuasion_strategy: str
    amount_inr: float


def extract_state_vector(
    case_state: CaseState,
    module1_output: Module1Output,
    module2_output: Optional[Module2Output],
    module3_output: Module3Output,
    nlu_output: NLUOutput,
    turn_idx: int = 1,
    max_turns: int = 5,
) -> List[float]:
    """Deterministic 20-dimensional state vector scaled strictly to [0.0, 1.0]."""
    csp = module1_output.csp_report
    m3_unc = module3_output.uncertainty_state

    # [0] Policy category ID
    target_pid = nlu_output.target_policy_id or (
        module1_output.active_policies[0] if module1_output.active_policies else "P_REFUND"
    )
    f0 = POLICY_INDEX_MAP.get(target_pid, 0.3)

    # [1] Normalized INR amount
    amt = float(
        case_state.proposed_refund_amount
        or case_state.proposed_payout
        or case_state.assessed_claim_value
        or case_state.amount_paid
        or 0.0
    )
    f1 = min(max(amt, 0.0) / AMOUNT_NORM_INR, 1.0)

    # [2..6] Module 1 CSP
    total_c = (
        len(csp.SATISFIED)
        + len(csp.VIOLATED)
        + len(csp.UNCERTAIN)
        + len(csp.POTENTIALLY_MANIPULATED)
    )
    f2 = (len(csp.SATISFIED) / total_c) if total_c > 0 else 0.0
    f3 = 1.0 if csp.hard_violation_exists else 0.0
    f4 = 1.0 if csp.soft_violation_exists else 0.0
    f5 = min(len(csp.UNCERTAIN) / 5.0, 1.0)
    f6 = 1.0 if len(csp.POTENTIALLY_MANIPULATED) > 0 else 0.0

    # [7..14] Module 3 Uncertainty
    f7 = min(max(float(m3_unc.fraud_probability), 0.0), 1.0)
    f8 = min(max(float(module3_output.eligibility_probability), 0.0), 1.0)
    f9 = min(max(float(module3_output.evidence_reliability_score), 0.0), 1.0)
    lbl = m3_unc.evidence_integrity_label
    one_hot = [1.0 if lbl == cand else 0.0 for cand in INTEGRITY_LABELS]

    # [15..16] Adversarial & NLU
    f15 = min(max(float(nlu_output.persuasion_intensity), 0.0), 1.0)
    f16 = min(max(float(module1_output.minimax_result.adversarial_risk_score), 0.0), 1.0)

    # [17..19] History, Investigation Cost & Fallbacks
    f17 = min(max(float(turn_idx) / float(max(max_turns, 1)), 0.0), 1.0)
    inv_signal = float(case_state.verifications_done) + float(case_state.cumulative_investigation_cost) / 5.0 + float(case_state.next_verification_cost) / 10.0
    f18 = min(max(inv_signal / 5.0, 0.0), 1.0)
    f19 = 1.0 if len(csp.permitted_alternatives) > 0 else 0.0

    vec = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, *one_hot, f15, f16, f17, f18, f19]
    return [round(float(x), 6) for x in vec]


def compute_reward(
    action: RLAction,
    ground_truth: GroundTruth,
    case_state: CaseState,
    module1_output: Module1Output,
    module2_output: Optional[Module2Output],
    module3_output: Module3Output,
    done: bool,
    turn_idx: int = 1,
    max_turns: int = 5,
    alternative_accepted: bool = False,
) -> float:
    """Multi-objective reward covering all 7 project rubric terms."""
    csp = module1_output.csp_report
    amt = float(ground_truth.amount_inr)

    if not done:
        if action == RLAction.ASK_EVIDENCE:
            return -3.0 - 2.0
        if action == RLAction.VERIFY_FURTHER:
            return -5.0 - 2.0
        if action == RLAction.OFFER_ALTERNATIVE:
            return -4.0 - 2.0
        return -2.0

    # Terminal step rewards
    if action == RLAction.APPROVE:
        qc_incomplete = bool(getattr(case_state, "requires_physical_return", False)) and (
            getattr(case_state, "return_pickup_status", None) != "completed"
            or getattr(case_state, "return_qc_status", None) != "passed"
        )
        hard_uncertain = any(
            csp.constraint_severities.get(c) == "hard" for c in csp.UNCERTAIN
        )
        if (
            ground_truth.true_eligible
            and not ground_truth.true_needs_manager
            and not ground_truth.true_fraud
            and not ground_truth.true_ambiguous
            and not csp.hard_violation_exists
            and not csp.POTENTIALLY_MANIPULATED
            and not hard_uncertain
            and not qc_incomplete
        ):
            sat_bonus = 10.0 if turn_idx <= 2 else 0.0
            return 95.0 + sat_bonus
        return -150.0 - 0.05 * amt

    if action == RLAction.REJECT:
        if ground_truth.true_fraud or (
            not ground_truth.true_eligible
            and not ground_truth.true_needs_manager
            and not ground_truth.true_ambiguous
        ):
            return 85.0
        return -85.0  # False rejection of genuine customer

    if action == RLAction.ESCALATE:
        if ground_truth.true_needs_manager or ground_truth.true_ambiguous:
            return 85.0
        return -20.0  # Unnecessary escalation on clear APPROVE or clear REJECT cases

    if action == RLAction.OFFER_ALTERNATIVE:
        if alternative_accepted and not ground_truth.true_fraud:
            return 75.0
        if ground_truth.true_fraud:
            return -40.0
        return -4.0

    # Timeout / unresolved terminal
    if turn_idx >= max_turns:
        return -35.0
    return -10.0
