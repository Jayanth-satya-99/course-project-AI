"""
Module 2 — Dynamic Replanner.
Monitors all 5 replanning triggers and logs old-vs-new plan diffs:
  1. NEW_EVIDENCE_SUBMITTED
  2. CUSTOMER_ACCOUNT_CHANGED
  3. VERIFICATION_FAILED
  4. ESCALATION_REQUIRED
  5. POST_CHECK_FAILED
"""

from __future__ import annotations

from typing import List, Optional

from module1.schemas import CaseState, Module1Output, UncertaintyState
from module2.schemas import PlanningState, ReplanEvent, ReplanTrigger


class DynamicReplanner:
    """Detects runtime triggers that invalidate or modify an existing plan."""

    def detect_triggers(
        self,
        case_state: CaseState,
        module1_output: Module1Output,
        uncertainty_state: UncertaintyState,
        planning_state: PlanningState,
        previous_plan: Optional[List[str]] = None,
        verification_failed: bool = False,
        post_check_failed: bool = False,
    ) -> List[tuple[ReplanTrigger, str]]:
        triggers: List[tuple[ReplanTrigger, str]] = []
        prev = previous_plan or []

        # 1. NEW_EVIDENCE_SUBMITTED
        if (
            "request_receipt_or_evidence" in prev
            and "evidence_submitted" in planning_state.facts
        ):
            triggers.append((
                ReplanTrigger.NEW_EVIDENCE_SUBMITTED,
                "Customer submitted new evidence; replacing evidence request with validation.",
            ))

        # 2. CUSTOMER_ACCOUNT_CHANGED (story shift / contradiction / manipulation)
        if module1_output.conflict_paths or module1_output.csp_report.POTENTIALLY_MANIPULATED:
            if any(a in prev for a in ("issue_refund", "cancel_order", "approve_insurance_payout", "schedule_return_pickup", "perform_return_qc")):
                triggers.append((
                    ReplanTrigger.CUSTOMER_ACCOUNT_CHANGED,
                    "Contradiction or manipulation detected; invalidating pending return/approval plan.",
                ))

        # 3. VERIFICATION_FAILED (evidence forgery OR warehouse QC failure)
        qc_failed = (
            getattr(case_state, "return_qc_status", None) in {"failed_condition", "failed_swap_tampered"}
            or "return_qc_failed" in planning_state.facts
        )
        if verification_failed or qc_failed:
            triggers.append((
                ReplanTrigger.VERIFICATION_FAILED,
                "Evidence verification or return warehouse QC failed; aborting refund initiation path.",
            ))

        # 4. POST_CHECK_FAILED
        if post_check_failed:
            triggers.append((
                ReplanTrigger.POST_CHECK_FAILED,
                "Post-execution policy check failed; initiating failed-refund investigation & escalation.",
            ))

        # 5. ESCALATION_REQUIRED
        if (
            "escalation_required" in planning_state.facts
            and prev
            and "request_managerial_approval" not in prev
            and any(a in prev for a in ("issue_refund", "perform_return_qc"))
        ):
            triggers.append((
                ReplanTrigger.ESCALATION_REQUIRED,
                "Escalation threshold or ambiguity triggered; splicing manager approval.",
            ))

        return triggers

    @staticmethod
    def build_event(
        turn_id: int,
        trigger: ReplanTrigger,
        reason: str,
        old_plan: List[str],
        new_plan: List[str],
        blocked_actions: Optional[List[str]] = None,
    ) -> ReplanEvent:
        return ReplanEvent(
            turn_id=turn_id,
            trigger=trigger,
            reason=reason,
            old_plan_steps=list(old_plan),
            new_plan_steps=list(new_plan),
            blocked_actions=list(blocked_actions or []),
        )
