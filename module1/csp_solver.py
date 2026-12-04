# Module 1 — Diagnostic CSP Solver, Propagation & 4-Way Classification
# ======================================================================
# Evaluates every active policy constraint (never halting on first failure)
# using recursive AST evaluation, Forward Checking / AC-3 propagation,
# 4-way classification (SATISFIED, VIOLATED, UNCERTAIN, POTENTIALLY_MANIPULATED),
# and strict legal action masking.

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from module1.evidence_graph import DynamicEvidenceGraph
from module1.policy_graph import PolicyGraph, extract_referenced_fields
from module1.schemas import (
    CSPReport,
    CaseState,
    ConstraintStatus,
    NLUOutput,
    UncertaintyState,
)


ALL_AGENT_ACTIONS = [
    "ASK_CLARIFICATION",
    "REQUEST_EVIDENCE",
    "RUN_VERIFICATION",
    "OFFER_ALTERNATIVE",
    "ESCALATE_MANAGER",
    "APPROVE",
    "REJECT",
]

NON_PHYSICAL_RETURN_CATEGORIES = {
    "perishable_grocery",
    "prepared_food",
    "digital_voucher",
}

ADVERSARIAL_TACTICS = {
    "review_threat",
    "prior_approval_claim",
    "urgency_pressure",
    "policy_loophole",
    "fabricated_evidence",
    "conflicting_statements",
    "story_shift",
}

PENDING_FIELD_VALUES: Dict[str, Set[str]] = {
    "evidence_verification_status": {"missing", "pending"},
    "previous_refund_check_status": {"pending"},
    "carrier_pod_check_status": {"pending"},
    "packing_weight_or_checklist_status": {"pending"},
    "manager_approval_status": {"pending"},
    "adjuster_report_status": {"pending"},
    "return_pickup_status": {"not_scheduled", "scheduled"},
    "return_qc_status": {"pending"},
    "refund_trigger_status": {"pending", "return_authorized_awaiting_pickup", "awaiting_return_qc"},
}


class DiagnosticCSPSolver:
    """Diagnostic Constraint Satisfaction & Propagation Solver."""

    def __init__(self, policy_graph: PolicyGraph):
        self.policy_graph = policy_graph

    def _tier_limit(self, policy_id: str, tier_name: str, fallback: float) -> float:
        pol = self.policy_graph.get_policy_by_id(policy_id)
        if pol and getattr(pol, "approval_tiers", None):
            for tier in pol.approval_tiers:
                if tier.get("tier") == tier_name and tier.get("max_amount_inr") is not None:
                    return float(tier["max_amount_inr"])
        return fallback

    def propagate(
        self,
        case_state: CaseState,
        active_policy_ids: List[str],
    ) -> Tuple[Dict[str, Any], Dict[str, Set[Any]], List[str]]:
        vdict = case_state.to_variable_dict()
        propagated_reqs: List[str] = []

        # 1. Arithmetic derivations
        if vdict.get("amount_paid") is not None:
            prior = float(vdict.get("prior_refunds_total") or 0.0)
            remaining = max(0.0, float(vdict["amount_paid"]) - prior)
            vdict["remaining_refundable_amount"] = remaining
            case_state.remaining_refundable_amount = remaining
            case_state.field_sources["remaining_refundable_amount"] = "derived"

        if vdict.get("proposed_refund_amount") is None and vdict.get("proposed_payout") is not None:
            vdict["proposed_refund_amount"] = vdict["proposed_payout"]

        # 2. Infer physical return lifecycle state cleanly (backward-compatible)
        req_phys = vdict.get("requires_physical_return")
        if req_phys is None:
            cat = vdict.get("product_category")
            req_phys = ("P_RETURN" in active_policy_ids) and (cat not in NON_PHYSICAL_RETURN_CATEGORIES)
            vdict["requires_physical_return"] = req_phys
            if hasattr(case_state, "requires_physical_return"):
                setattr(case_state, "requires_physical_return", req_phys)

        if req_phys:
            if vdict.get("refund_trigger_status") == "return_received_and_inspected":
                if vdict.get("return_pickup_status") in (None, "not_applicable"):
                    vdict["return_pickup_status"] = "completed"
                if vdict.get("return_qc_status") in (None, "not_applicable"):
                    vdict["return_qc_status"] = "passed"
            else:
                if vdict.get("return_pickup_status") in (None, "not_applicable"):
                    vdict["return_pickup_status"] = "not_scheduled"
                if vdict.get("return_qc_status") in (None, "not_applicable"):
                    vdict["return_qc_status"] = "pending"

        # 3. Initialize finite variable domains
        domains: Dict[str, Set[Any]] = {
            "manager_approval_status": (
                {vdict["manager_approval_status"]}
                if vdict.get("manager_approval_status") is not None
                else {"not_required", "pending", "approved", "rejected"}
            ),
            "evidence_verification_status": (
                {vdict["evidence_verification_status"]}
                if vdict.get("evidence_verification_status") is not None
                else {"missing", "pending", "verified", "rejected"}
            ),
            "police_report_verified": (
                {vdict["police_report_verified"]}
                if vdict.get("police_report_verified") is not None
                else {True, False}
            ),
            "prior_approval_ticket_verified": (
                {vdict["prior_approval_ticket_verified"]}
                if vdict.get("prior_approval_ticket_verified") is not None
                else {True, False}
            ),
            "return_pickup_status": (
                {vdict["return_pickup_status"]}
                if vdict.get("return_pickup_status") is not None
                else {"not_scheduled", "scheduled", "completed", "failed"}
            ),
            "return_qc_status": (
                {vdict["return_qc_status"]}
                if vdict.get("return_qc_status") is not None
                else {"pending", "passed", "failed_condition", "failed_swap_tampered"}
            ),
        }

        # 4. AC-3 / Forward-Checking arc propagation
        proposed = vdict.get("proposed_refund_amount")
        auto_limit = float(self.policy_graph.global_thresholds.get("auto_refund_limit_inr", 500))
        mgr_threshold = float(self.policy_graph.global_thresholds.get("manager_approval_threshold_inr", 2500))
        iqm_photo_limit = self._tier_limit("P_ITEM_QUALITY_OR_MISSING", "low_value_instant", 300.0)
        ins_mgr_limit = self._tier_limit("P_INSURANCE", "standard_claim", 5000.0)

        if proposed is not None and float(proposed) > mgr_threshold and "P_REFUND" in active_policy_ids:
            domains["manager_approval_status"] &= {"approved"}
            propagated_reqs.append(
                f"REF_C7: proposed_refund_amount ({proposed}) > {mgr_threshold} -> requires manager_approval_status='approved'"
            )

        if proposed is not None and float(proposed) > iqm_photo_limit and "P_ITEM_QUALITY_OR_MISSING" in active_policy_ids:
            domains["evidence_verification_status"] &= {"verified"}
            propagated_reqs.append(
                f"IQM_C3: proposed_refund_amount ({proposed}) > {iqm_photo_limit} -> requires evidence_verification_status='verified'"
            )

        if proposed is not None and float(proposed) > auto_limit and "P_REFUND" in active_policy_ids:
            domains["evidence_verification_status"] &= {"verified"}
            propagated_reqs.append(
                f"REF_C8: proposed_refund_amount ({proposed}) > {auto_limit} -> requires verified evidence and fraud_probability < 0.35"
            )

        proposed_payout = vdict.get("proposed_payout")
        if proposed_payout is not None and float(proposed_payout) > ins_mgr_limit and "P_INSURANCE" in active_policy_ids:
            domains["manager_approval_status"] &= {"approved"}
            propagated_reqs.append(
                f"INS_C7: proposed_payout ({proposed_payout}) > {ins_mgr_limit} -> requires manager_approval_status='approved'"
            )

        if req_phys and "P_REFUND" in active_policy_ids:
            domains["return_pickup_status"] &= {"completed"}
            domains["return_qc_status"] &= {"passed"}
            propagated_reqs.append(
                "REF_C9/REF_C10: requires_physical_return=True -> requires return_pickup_status='completed' and return_qc_status='passed' before refund initiation"
            )

        if vdict.get("incident_type") in {"theft", "loss"}:
            domains["police_report_verified"] &= {True}
            propagated_reqs.append(
                f"INS_C4: incident_type='{vdict.get('incident_type')}' -> requires police_report_verified=True"
            )

        if vdict.get("customer_claims_prior_approval") is True:
            domains["prior_approval_ticket_verified"] &= {True}
            propagated_reqs.append(
                "ABU_C3: customer_claims_prior_approval=True -> requires prior_approval_ticket_verified=True"
            )

        return vdict, domains, propagated_reqs

    def _resolve_operand(self, operand: Dict[str, Any], vdict: Dict[str, Any]) -> Tuple[Any, bool]:
        if "field" in operand:
            val = vdict.get(operand["field"])
            if val is None:
                return None, True
            return val, False
        if "value" in operand:
            return operand["value"], False
        return None, True

    def evaluate_node(self, node: Dict[str, Any], vdict: Dict[str, Any]) -> str:
        ntype = node.get("type")
        if ntype is None:
            if "left" in node and "operator" in node:
                ntype = "comparison"
            elif "field" in node and "operator" in node:
                ntype = "presence"
            elif "conditions" in node:
                ntype = "all"

        if ntype == "presence":
            field_name = node.get("field")
            op = node.get("operator", "is_not_null")
            val = vdict.get(field_name)
            if val is None:
                return ConstraintStatus.UNCERTAIN.value
            if op == "is_not_null":
                return ConstraintStatus.SATISFIED.value
            if op == "is_not_empty":
                if isinstance(val, (str, list, dict)) and len(val) == 0:
                    return ConstraintStatus.VIOLATED.value
                return ConstraintStatus.SATISFIED.value
            return ConstraintStatus.UNCERTAIN.value

        if ntype == "comparison":
            left_spec = node.get("left", {})
            right_spec = node.get("right", {})
            left_val, left_missing = self._resolve_operand(left_spec, vdict)
            right_val, right_missing = self._resolve_operand(right_spec, vdict)
            if left_missing or right_missing:
                return ConstraintStatus.UNCERTAIN.value

            op = node.get("operator")
            try:
                if op == "==":
                    ok = left_val == right_val
                elif op == "!=":
                    ok = left_val != right_val
                elif op == "<":
                    ok = left_val < right_val
                elif op == "<=":
                    ok = left_val <= right_val
                elif op == ">":
                    ok = left_val > right_val
                elif op == ">=":
                    ok = left_val >= right_val
                elif op == "in":
                    ok = left_val in right_val
                elif op == "not_in":
                    ok = left_val not in right_val
                else:
                    return ConstraintStatus.UNCERTAIN.value
            except TypeError:
                return ConstraintStatus.UNCERTAIN.value

            if ok:
                return ConstraintStatus.SATISFIED.value

            # Leaf-level pending/missing check so an unrelated branch in `any` never masks a true VIOLATED branch
            left_field = left_spec.get("field")
            if left_field and left_val in PENDING_FIELD_VALUES.get(left_field, set()):
                return ConstraintStatus.UNCERTAIN.value
            return ConstraintStatus.VIOLATED.value

        if ntype == "all":
            statuses = [self.evaluate_node(sub, vdict) for sub in node.get("conditions", [])]
            if ConstraintStatus.VIOLATED.value in statuses:
                return ConstraintStatus.VIOLATED.value
            if ConstraintStatus.UNCERTAIN.value in statuses:
                return ConstraintStatus.UNCERTAIN.value
            return ConstraintStatus.SATISFIED.value

        if ntype == "any":
            statuses = [self.evaluate_node(sub, vdict) for sub in node.get("conditions", [])]
            if ConstraintStatus.SATISFIED.value in statuses:
                return ConstraintStatus.SATISFIED.value
            if ConstraintStatus.UNCERTAIN.value in statuses:
                return ConstraintStatus.UNCERTAIN.value
            return ConstraintStatus.VIOLATED.value

        if ntype == "conditional":
            if_status = self.evaluate_node(node["if"], vdict)
            if if_status == ConstraintStatus.VIOLATED.value:
                return ConstraintStatus.SATISFIED.value
            if if_status == ConstraintStatus.UNCERTAIN.value:
                return ConstraintStatus.UNCERTAIN.value
            return self.evaluate_node(node["then"], vdict)

        return ConstraintStatus.UNCERTAIN.value

    def evaluate(
        self,
        case_state: CaseState,
        active_policy_ids: List[str],
        evidence_graph: DynamicEvidenceGraph,
        nlu_output: NLUOutput,
        uncertainty_state: UncertaintyState,
    ) -> CSPReport:
        vdict, _, propagated_reqs = self.propagate(case_state, active_policy_ids)
        contradicted_fields = evidence_graph.get_contradicted_fields()
        has_adversarial_tactic = any(t in ADVERSARIAL_TACTICS for t in (nlu_output.persuasion_tactics or []))

        satisfied: List[str] = []
        violated: List[str] = []
        uncertain: List[str] = []
        potentially_manipulated: List[str] = []
        severities: Dict[str, str] = {}
        hard_violation_exists = False
        soft_violation_exists = False
        missing_fields: List[str] = []
        missing_seen: Set[str] = set()
        permitted_alternatives: List[str] = []
        alt_seen: Set[str] = set()

        for pid in active_policy_ids:
            policy = self.policy_graph.get_policy_by_id(pid)
            if not policy:
                continue

            for alt in policy.alternatives_on_violation:
                if alt not in alt_seen:
                    alt_seen.add(alt)
                    permitted_alternatives.append(alt)

            for constraint in policy.get_all_constraints():
                cid = constraint["constraint_id"]
                severity = constraint.get("severity", "hard")
                manipulable = bool(constraint.get("manipulable", False))
                severities[cid] = severity

                ref_fields = extract_referenced_fields(constraint)
                evidence_graph.bind_constraint_evidence(cid, ref_fields)

                raw_status = self.evaluate_node(constraint, vdict)

                is_manipulated = False
                if manipulable:
                    has_contradiction = any(f in contradicted_fields for f in ref_fields)
                    bad_integrity = (
                        vdict.get("evidence_integrity_label") in {"contradictory", "fabricated"}
                        or uncertainty_state.evidence_integrity_label in {"contradictory", "fabricated"}
                    )
                    unverified_prior_approval = (
                        cid == "ABU_C3"
                        and vdict.get("customer_claims_prior_approval") is True
                        and vdict.get("prior_approval_ticket_verified") is not True
                    )
                    qc_swap_fraud = (
                        cid == "REF_C10"
                        and vdict.get("return_qc_status") == "failed_swap_tampered"
                    )
                    # Do not penalize a genuine emotionally distressed user missing a doc unless adversarial tactics exist
                    persuasion_limit = float(
                        self.policy_graph.global_thresholds.get("persuasion_manipulation_threshold", 0.60)
                    )
                    high_persuasion_attack = (
                        nlu_output.persuasion_intensity >= persuasion_limit
                        and (
                            raw_status == ConstraintStatus.VIOLATED.value
                            or (raw_status == ConstraintStatus.UNCERTAIN.value and has_adversarial_tactic)
                        )
                    )
                    if (
                        has_contradiction
                        or (bad_integrity and raw_status != ConstraintStatus.SATISFIED.value)
                        or unverified_prior_approval
                        or qc_swap_fraud
                        or high_persuasion_attack
                    ):
                        is_manipulated = True

                if is_manipulated:
                    potentially_manipulated.append(cid)
                    if severity == "hard":
                        hard_violation_exists = True
                elif raw_status == ConstraintStatus.UNCERTAIN.value:
                    uncertain.append(cid)
                    for f in ref_fields:
                        val = vdict.get(f)
                        pending_vals = PENDING_FIELD_VALUES.get(f)
                        is_pending_val = isinstance(val, str) and bool(pending_vals) and val in pending_vals
                        if (val is None or is_pending_val) and f not in missing_seen:
                            missing_seen.add(f)
                            missing_fields.append(f)
                elif raw_status == ConstraintStatus.SATISFIED.value:
                    satisfied.append(cid)
                else:
                    violated.append(cid)
                    if severity == "hard":
                        hard_violation_exists = True
                    else:
                        soft_violation_exists = True

        fraud_prob = float(uncertainty_state.fraud_probability or vdict.get("fraud_probability") or 0.0)
        proposed_amt = float(vdict.get("proposed_refund_amount") or vdict.get("proposed_payout") or 0.0)
        auto_limit = float(self.policy_graph.global_thresholds.get("auto_refund_limit_inr", 500))
        fraud_esc_min = float(self.policy_graph.global_thresholds.get("fraud_escalation_min_threshold", 0.35))
        fraud_block = float(self.policy_graph.global_thresholds.get("fraud_auto_block_threshold", 0.70))

        return_qc_incomplete = bool(vdict.get("requires_physical_return")) and (
            vdict.get("return_pickup_status") != "completed"
            or vdict.get("return_qc_status") != "passed"
        )
        hard_uncertain = any(severities.get(cid) == "hard" for cid in uncertain)
        block_approve = (
            hard_violation_exists
            or len(potentially_manipulated) > 0
            or hard_uncertain
            or return_qc_incomplete
            or (fraud_prob >= fraud_esc_min and proposed_amt > auto_limit)
            or fraud_prob >= fraud_block
        )

        legal_actions = [
            act for act in ALL_AGENT_ACTIONS
            if not (act == "APPROVE" and block_approve)
        ]

        return CSPReport(
            SATISFIED=satisfied,
            VIOLATED=violated,
            UNCERTAIN=uncertain,
            POTENTIALLY_MANIPULATED=potentially_manipulated,
            hard_violation_exists=hard_violation_exists,
            soft_violation_exists=soft_violation_exists,
            constraint_severities=severities,
            propagated_requirements=propagated_reqs,
            missing_fields_for_planner=missing_fields,
            permitted_alternatives=permitted_alternatives,
            legal_actions_mask=legal_actions,
        )
