"""
Module 2 — Irreversible Action Safety Gate (ExecutionGuard).
Enforces pre-execution CSP/policy/manager-tier preconditions before any
irreversible action runs, and evaluates post_execution_checks from policies.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from module1.schemas import CaseState, Module1Output, UncertaintyState
from module2.schemas import PlanAction


class ExecutionGuard:
    """Hard runtime firewall for irreversible actions and post-execution verification."""

    def __init__(self, policy_path: Optional[str] = None):
        self.policy_path = Path(policy_path) if policy_path else (
            Path(__file__).resolve().parent.parent / "policies.json"
        )
        self.policies_by_id: Dict[str, Dict[str, Any]] = {}
        self.global_thresholds: Dict[str, Any] = {}
        self._load_policies()

    def _load_policies(self) -> None:
        if not self.policy_path.exists():
            return
        data = json.loads(self.policy_path.read_text(encoding="utf-8"))
        self.global_thresholds = data.get("global_thresholds", {})
        for p in data.get("policies", []):
            pid = p.get("policy_id")
            if pid:
                self.policies_by_id[pid] = p

    def verify_before_execute(
        self,
        action: PlanAction,
        case_state: CaseState,
        module1_output: Module1Output,
        uncertainty_state: UncertaintyState,
    ) -> Tuple[bool, Optional[str]]:
        """
        Pre-execution safety gate. Returns (allowed, block_reason).
        """
        if not action.irreversible:
            return True, None

        csp = module1_output.csp_report
        legal_mask = set(csp.legal_actions_mask)
        fraud_prob = float(uncertainty_state.fraud_probability)
        proposed_amt = float(
            case_state.proposed_refund_amount
            or case_state.proposed_payout
            or case_state.amount_paid
            or 0.0
        )

        # Payout / Cancellation terminal actions
        if action.name in {"issue_refund", "cancel_order", "approve_insurance_payout"}:
            # Physical Return -> Reverse Pickup -> Warehouse QC firewall
            if action.name == "issue_refund" and bool(getattr(case_state, "requires_physical_return", False)):
                pickup_st = getattr(case_state, "return_pickup_status", None)
                qc_st = getattr(case_state, "return_qc_status", None)
                if pickup_st != "completed":
                    return (
                        False,
                        f"Blocked issue_refund: physical return requires completed reverse pickup first (current: '{pickup_st}').",
                    )
                if qc_st != "passed":
                    return (
                        False,
                        f"Blocked issue_refund: physical return must pass warehouse QC before refund initiation (current: '{qc_st}').",
                    )

            if "APPROVE" not in legal_mask:
                return False, f"Blocked {action.name}: APPROVE is masked out in Module 1 legal_actions_mask."
            if csp.hard_violation_exists:
                return False, f"Blocked {action.name}: hard CSP constraint violation exists ({csp.VIOLATED})."
            if csp.POTENTIALLY_MANIPULATED:
                return False, f"Blocked {action.name}: manipulation flags active ({csp.POTENTIALLY_MANIPULATED})."
            hard_uncertain = [c for c in csp.UNCERTAIN if csp.constraint_severities.get(c) == "hard"]
            if hard_uncertain:
                return False, f"Blocked {action.name}: unresolved hard UNCERTAIN constraints ({hard_uncertain})."

            ins_mgr_limit = float(self.global_thresholds.get("insurance_manager_threshold_inr", 5000.0))
            mgr_limit = ins_mgr_limit if action.name == "approve_insurance_payout" else float(
                self.global_thresholds.get("manager_approval_threshold_inr", 2500)
            )
            if proposed_amt > mgr_limit and case_state.manager_approval_status != "approved":
                return (
                    False,
                    f"Blocked {action.name}: amount ₹{proposed_amt:.0f} > ₹{mgr_limit:.0f} requires manager_approval_status='approved'.",
                )

            auto_block = float(self.global_thresholds.get("fraud_auto_block_threshold", 0.70))
            if fraud_prob >= auto_block:
                return False, f"Blocked {action.name}: fraud_probability ({fraud_prob:.2f}) >= {auto_block:.2f}."

            return True, None

        # Terminal rejection guard (protects genuine incomplete-doc customers)
        if action.name == "reject_request":
            if "REJECT" not in legal_mask:
                return False, "Blocked reject_request: REJECT not in legal_actions_mask."
            qc_failed = getattr(case_state, "return_qc_status", None) in {"failed_condition", "failed_swap_tampered"}
            auto_block = float(self.global_thresholds.get("fraud_auto_block_threshold", 0.70))
            if (
                not csp.hard_violation_exists
                and not csp.POTENTIALLY_MANIPULATED
                and not qc_failed
                and len(csp.UNCERTAIN) > 0
                and fraud_prob < auto_block
                and case_state.manager_approval_status != "rejected"
            ):
                return (
                    False,
                    "Blocked premature reject_request: genuine customer has missing/uncertain docs and low fraud risk.",
                )
            return True, None

        return True, None

    def verify_post_execution(
        self,
        policy_ids: List[str],
        updated_state_fields: Dict[str, Any],
    ) -> Tuple[bool, List[str]]:
        """
        Evaluate post_execution_checks from policies.json after a terminal action runs.
        Returns (all_passed, failed_check_ids).
        """
        failed: List[str] = []
        for pid in policy_ids:
            policy = self.policies_by_id.get(pid)
            if not policy:
                continue
            for chk in policy.get("post_execution_checks", []):
                cid = chk.get("check_id", "POST_CHK")
                field = chk.get("field")
                op = chk.get("operator", "==")
                expected = chk.get("value")
                if field not in updated_state_fields:
                    # Only enforce post-checks relevant to fields produced by this execution
                    continue
                actual = updated_state_fields.get(field)
                ok = True
                if op == "==":
                    ok = actual == expected
                elif op == "!=":
                    ok = actual != expected
                elif op == "in":
                    ok = actual in expected
                if not ok:
                    failed.append(cid)
        return (len(failed) == 0), failed
