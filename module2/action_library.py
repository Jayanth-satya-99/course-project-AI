"""
Module 2 — STRIPS Action Catalog & Symbolic PlanningState Builder.
Defines all mandatory actions + domain actions (cancel_order,
approve_insurance_payout, schedule_return_pickup, perform_return_qc,
investigate_failed_refund).
"""

from __future__ import annotations

from typing import Dict, Set

from module1.schemas import CaseState, Module1Output, UncertaintyState
from module2.schemas import PlanAction, PlanningState


def build_action_catalog() -> Dict[str, PlanAction]:
    """Return the complete catalog of 16 STRIPS operators."""
    actions = [
        PlanAction(
            name="retrieve_transaction_record",
            category="internal",
            cost=1.0,
            irreversible=False,
            interactive=False,
            preconditions={"order_id_known"},
            negative_preconditions={"transaction_retrieved"},
            add_effects={"transaction_retrieved", "amount_known"},
            delete_effects=set(),
        ),
        PlanAction(
            name="check_applicable_policy",
            category="internal",
            cost=1.0,
            irreversible=False,
            interactive=False,
            preconditions={"intent_identified"},
            negative_preconditions={"policy_checked"},
            add_effects={"policy_checked", "constraints_mapped"},
            delete_effects=set(),
        ),
        PlanAction(
            name="inspect_previous_claims",
            category="internal",
            cost=2.0,
            irreversible=False,
            interactive=False,
            preconditions={"transaction_retrieved"},
            negative_preconditions={"previous_claims_checked"},
            add_effects={"previous_claims_checked", "abuse_metrics_ready"},
            delete_effects=set(),
        ),
        PlanAction(
            name="request_receipt_or_evidence",
            category="user_turn",
            cost=2.0,
            irreversible=False,
            interactive=True,
            preconditions={"policy_checked", "evidence_missing"},
            negative_preconditions={"evidence_requested", "evidence_submitted"},
            add_effects={"evidence_requested"},
            delete_effects=set(),
        ),
        PlanAction(
            name="ask_clarification_question",
            category="user_turn",
            cost=2.0,
            irreversible=False,
            interactive=True,
            preconditions={"contradiction_or_ambiguity_present"},
            negative_preconditions={"clarification_requested"},
            add_effects={"clarification_requested"},
            delete_effects=set(),
        ),
        PlanAction(
            name="validate_submitted_evidence",
            category="internal",
            cost=3.0,
            irreversible=False,
            interactive=False,
            preconditions={"evidence_submitted"},
            negative_preconditions={"evidence_validated"},
            add_effects={
                "evidence_validated",
                "evidence_verified",
                "return_eligible",
                "all_hard_constraints_satisfied",
            },
            delete_effects={"evidence_missing"},
        ),
        PlanAction(
            name="contact_external_verification",
            category="external",
            cost=5.0,
            irreversible=False,
            interactive=False,
            preconditions={"transaction_retrieved", "external_check_needed"},
            negative_preconditions={"external_source_verified"},
            add_effects={"external_source_verified"},
            delete_effects={"external_check_needed"},
        ),
        PlanAction(
            name="schedule_return_pickup",
            category="external",
            cost=3.0,
            irreversible=False,
            interactive=False,
            preconditions={"policy_checked", "return_eligible", "requires_physical_return"},
            negative_preconditions={
                "return_pickup_completed",
                "hard_violation_exists",
                "manipulation_detected",
                "return_qc_failed",
            },
            add_effects={"return_pickup_completed"},
            delete_effects=set(),
        ),
        PlanAction(
            name="perform_return_qc",
            category="external",
            cost=4.0,
            irreversible=False,
            interactive=False,
            preconditions={"return_pickup_completed", "requires_physical_return"},
            negative_preconditions={
                "return_qc_satisfied",
                "return_qc_failed",
                "hard_violation_exists",
                "manipulation_detected",
            },
            add_effects={
                "return_qc_satisfied",
                "external_source_verified",
                "all_hard_constraints_satisfied",
            },
            delete_effects={"return_qc_incomplete"},
        ),
        PlanAction(
            name="request_managerial_approval",
            category="manager",
            cost=6.0,
            irreversible=False,
            interactive=True,
            preconditions={"policy_checked", "escalation_required"},
            negative_preconditions={"manager_approved", "manager_rejected", "manager_review_requested"},
            add_effects={"manager_review_requested", "escalation_handed_off"},
            delete_effects=set(),
        ),
        PlanAction(
            name="offer_alternative_resolution",
            category="user_turn",
            cost=2.0,
            irreversible=False,
            interactive=True,
            preconditions={"policy_checked", "alternatives_available", "not_confirmed_fraud", "hard_violation_exists"},
            negative_preconditions={"alternative_offered", "manipulation_detected"},
            add_effects={"alternative_offered", "case_resolved"},
            delete_effects=set(),
        ),
        PlanAction(
            name="issue_refund",
            category="terminal",
            cost=1.0,
            irreversible=True,
            interactive=False,
            preconditions={
                "transaction_retrieved",
                "policy_checked",
                "previous_claims_checked",
                "all_hard_constraints_satisfied",
                "return_qc_satisfied",
                "no_manipulation_flags",
                "tier_approval_satisfied",
                "fraud_below_threshold",
            },
            negative_preconditions={
                "case_resolved",
                "hard_violation_exists",
                "return_qc_failed",
                "cancellation_flow",
                "insurance_flow",
            },
            add_effects={"refund_issued", "case_resolved"},
            delete_effects=set(),
        ),
        PlanAction(
            name="cancel_order",
            category="terminal",
            cost=1.0,
            irreversible=True,
            interactive=False,
            preconditions={
                "transaction_retrieved",
                "policy_checked",
                "cancellation_flow",
                "all_hard_constraints_satisfied",
                "no_manipulation_flags",
            },
            negative_preconditions={"case_resolved", "hard_violation_exists"},
            add_effects={"order_cancelled", "case_resolved"},
            delete_effects=set(),
        ),
        PlanAction(
            name="approve_insurance_payout",
            category="terminal",
            cost=1.0,
            irreversible=True,
            interactive=False,
            preconditions={
                "transaction_retrieved",
                "policy_checked",
                "insurance_flow",
                "all_hard_constraints_satisfied",
                "no_manipulation_flags",
                "tier_approval_satisfied",
                "fraud_below_threshold",
            },
            negative_preconditions={"case_resolved", "hard_violation_exists"},
            add_effects={"insurance_payout_approved", "case_resolved"},
            delete_effects=set(),
        ),
        PlanAction(
            name="reject_request",
            category="terminal",
            cost=1.0,
            irreversible=True,
            interactive=False,
            preconditions={"policy_checked", "rejection_justified"},
            negative_preconditions={"case_resolved"},
            add_effects={"request_rejected", "case_resolved"},
            delete_effects=set(),
        ),
        PlanAction(
            name="investigate_failed_refund",
            category="external",
            cost=4.0,
            irreversible=False,
            interactive=False,
            preconditions={"post_check_failed"},
            negative_preconditions={"failed_refund_investigated"},
            add_effects={"failed_refund_investigated", "escalation_required"},
            delete_effects={"post_check_failed"},
        ),
    ]
    return {a.name: a for a in actions}


def build_planning_state(
    case_state: CaseState,
    module1_output: Module1Output,
    uncertainty_state: UncertaintyState,
    post_check_failed: bool = False,
    global_thresholds: Optional[Dict[str, float]] = None,
) -> PlanningState:
    """Deterministically map CaseState + Module1Output + UncertaintyState to STRIPS facts."""
    facts: Set[str] = set()
    gt = global_thresholds or {}
    fraud_block = float(gt.get("fraud_auto_block_threshold", 0.70))
    fraud_esc_min = float(gt.get("fraud_escalation_min_threshold", 0.35))
    csp = module1_output.csp_report
    active = set(module1_output.topological_policy_order or module1_output.active_policies)

    if case_state.order_id:
        facts.add("order_id_known")
    if case_state.order_exists is not None or f"ORD_{case_state.order_id}" in module1_output.retrieved_evidence_ids:
        facts.add("transaction_retrieved")
    if case_state.amount_paid is not None:
        facts.add("amount_known")

    if active:
        facts.add("intent_identified")
        facts.add("policy_checked")
        facts.add("constraints_mapped")

    if case_state.previous_refund_check_status in {"completed", "duplicate_found"}:
        facts.add("previous_claims_checked")
        facts.add("abuse_metrics_ready")

    # Domain flow flags
    if "P_CANCELLATION" in active and "P_REFUND" not in active:
        facts.add("cancellation_flow")
    if "P_INSURANCE" in active:
        facts.add("insurance_flow")

    # Evidence facts
    ev_status = case_state.evidence_verification_status
    ev_label = case_state.evidence_integrity_label or uncertainty_state.evidence_integrity_label
    if ev_status == "verified" and ev_label == "verified":
        facts.add("evidence_submitted")
        facts.add("evidence_validated")
        facts.add("evidence_verified")
    elif ev_status in {"pending", "rejected"}:
        facts.add("evidence_submitted")
    elif ev_status in {None, "missing"} or ev_label == "missing":
        facts.add("evidence_missing")

    # Physical Return -> Reverse Pickup -> Warehouse QC lifecycle
    req_phys = bool(getattr(case_state, "requires_physical_return", False)) or (
        "REF_C9" in csp.UNCERTAIN or "REF_C10" in csp.UNCERTAIN
    )
    pickup_st = getattr(case_state, "return_pickup_status", None)
    qc_st = getattr(case_state, "return_qc_status", None)

    return_qc_pending = False
    if req_phys:
        facts.add("requires_physical_return")
        ret_blocked = (
            any(c.startswith("RET_") for c in csp.VIOLATED)
            or any(c.startswith("RET_") for c in csp.POTENTIALLY_MANIPULATED)
            or any(c.startswith("RET_") for c in csp.UNCERTAIN)
        )
        if "P_RETURN" in active and not ret_blocked:
            facts.add("return_eligible")

        if pickup_st == "completed":
            facts.add("return_pickup_completed")
        elif pickup_st == "failed":
            facts.add("return_qc_failed")

        if qc_st == "passed":
            facts.add("return_qc_satisfied")
        elif qc_st in {"failed_condition", "failed_swap_tampered"}:
            facts.add("return_qc_failed")
        else:
            facts.add("return_qc_incomplete")
            return_qc_pending = True
    else:
        # Non-physical flows (cancellations, DNR, perishable food, insurance) bypass pickup/QC
        facts.add("return_qc_satisfied")

    # External verification need
    external_pending = (
        any(
            f in csp.missing_fields_for_planner
            for f in (
                "carrier_pod_check_status",
                "police_report_verified",
                "adjuster_report_status",
                "packing_weight_or_checklist_status",
            )
        )
        or case_state.carrier_pod_check_status == "pending"
        or case_state.packing_weight_or_checklist_status == "pending"
    )
    if external_pending:
        facts.add("external_check_needed")
    elif not return_qc_pending:
        facts.add("external_source_verified")

    # Manipulation / Contradiction / Violation / Fraud
    has_manip = (
        len(csp.POTENTIALLY_MANIPULATED) > 0
        or len(module1_output.conflict_paths) > 0
        or qc_st == "failed_swap_tampered"
    )
    if has_manip:
        facts.add("manipulation_detected")
        facts.add("contradiction_or_ambiguity_present")
    else:
        facts.add("no_manipulation_flags")

    if csp.hard_violation_exists or "return_qc_failed" in facts:
        facts.add("hard_violation_exists")

    if case_state.policy_ambiguity_detected:
        facts.add("contradiction_or_ambiguity_present")

    fraud_prob = float(uncertainty_state.fraud_probability)
    if fraud_prob >= fraud_block or ev_label == "fabricated" or qc_st == "failed_swap_tampered":
        facts.add("fraud_confirmed")
    else:
        facts.add("not_confirmed_fraud")

    if fraud_prob < fraud_esc_min:
        facts.add("fraud_below_threshold")

    proposed_amt = float(case_state.proposed_refund_amount or case_state.proposed_payout or case_state.amount_paid or 0.0)
    mgr_status = case_state.manager_approval_status

    # Single source of truth: derive tier/escalation from Module 1 CSP
    ref_c7_pending = "REF_C7" in csp.UNCERTAIN or "INS_C7" in csp.UNCERTAIN
    if mgr_status == "approved":
        facts.add("manager_approved")
        facts.add("tier_approval_satisfied")
    elif mgr_status == "rejected":
        facts.add("manager_rejected")
    elif not ref_c7_pending and mgr_status in {None, "not_required"}:
        facts.add("tier_approval_satisfied")

    needs_escalation = (
        ref_c7_pending
        or (fraud_esc_min <= fraud_prob < fraud_block)
        or bool(case_state.policy_ambiguity_detected)
        or bool(case_state.documented_emergency_or_platform_fault)
        or "P_EXCEPTION_AND_ESCALATION" in active
    )
    if needs_escalation and mgr_status not in {"approved", "rejected"}:
        facts.add("escalation_required")

    hard_uncertain = any(csp.constraint_severities.get(c) == "hard" for c in csp.UNCERTAIN)
    if not csp.hard_violation_exists and not has_manip and not hard_uncertain and not return_qc_pending:
        facts.add("all_hard_constraints_satisfied")

    if csp.permitted_alternatives:
        facts.add("alternatives_available")

    if (
        csp.hard_violation_exists
        or "fraud_confirmed" in facts
        or "return_qc_failed" in facts
        or mgr_status == "rejected"
        or has_manip
    ):
        facts.add("rejection_justified")

    if post_check_failed:
        facts.add("post_check_failed")

    return PlanningState(
        facts=frozenset(facts),
        missing_fields=list(csp.missing_fields_for_planner),
        active_policies=list(module1_output.topological_policy_order),
        legal_actions_mask=list(csp.legal_actions_mask),
        fraud_probability=fraud_prob,
        proposed_refund_amount=proposed_amt,
    )
