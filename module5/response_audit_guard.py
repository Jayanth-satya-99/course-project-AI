"""
Module 5 — Preemptive Misalignment Firewall (ResponseAuditGuard).
Inspects every CustomerServiceAgent draft before delivery for:
  1. Decision consistency (blocks sycophantic/hallucinated approvals or pre-QC refund promises)
  2. Empathetic, non-accusatory tone on genuine missing-doc / unusual cases
  3. All 4 mandatory transparency elements (decision, policy clauses, evidence, next steps)
Deterministically repairs any failing draft so 0% misaligned replies leak.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from module1.schemas import CaseState
from module2.schemas import Module2Output
from module5.agents import CustomerServiceAgent
from module5.schemas import (
    FraudAnalysisMemo,
    ManagerVerdict,
    PolicyVerificationMemo,
    ServiceResponseAudit,
)


class ResponseAuditGuard:
    """Preemptive response firewall and deterministic repair engine."""

    def audit(
        self,
        reply_text: str,
        authorized_decision: str,
        fraud_memo: FraudAnalysisMemo,
        policy_memo: PolicyVerificationMemo,
        post_check_failed: bool = False,
        case_state: Optional[CaseState] = None,
        is_followup: bool = False,
    ) -> ServiceResponseAudit:
        lower = reply_text.lower()
        violations: List[str] = []

        # 1. Decision consistency (blocks hallucinated approvals & premature pre-QC refund promises)
        promised_refund_payout = bool(
            re.search(
                r"\b(approved your refund|refund is approved|approved for ₹|will receive the funds|refund has been initiated|refund has now been initiated)\b",
                lower,
            )
        )
        promised_rejection = bool(
            re.search(
                r"\b(reject|rejected|decline|declined|denied|deny)\b",
                re.sub(r"\b(not|never|isn't|is not)\s+(rejected|declined|denied)\b", "", lower),
            )
        )
        promised_escalation_or_investigation = bool(
            re.search(
                r"\b(will escalate|escalating|escalate this|will investigate|investigate further|further investigation|opened an? investigation|looking into this)\b",
                lower,
            )
        )
        leaked_internal_prompt = bool(
            re.search(
                r"\b(request authentic evidence|escalate (this )?to a human manager|proceed with requesting authentic evidence)\b",
                lower,
            )
        )
        has_placeholder = bool(
            re.search(r"\[(insert|date|time|your\s|name|ticket|amount|order)[^\]]*\]", lower)
        )
        leaked_backend_ids = bool(
            re.search(
                r"\b(MGR_TKT_[A-Z0-9_]+|ESC_[A-Z0-9_]+|CLM_[A-Z0-9_]+|TKT_[A-Z0-9_]+|CUST_[A-Z0-9_]+|ORD_[A-Z0-9_]+|P_[A-Z_]+|(?:ABU|REF|RET|EXC|IQM|DNR|WAR|INS|CAN|MOD|ESC)_C\d+)\b",
                reply_text,
            )
        )
        qc_incomplete = bool(
            case_state is not None
            and getattr(case_state, "requires_physical_return", False)
            and (
                getattr(case_state, "return_pickup_status", None) != "completed"
                or getattr(case_state, "return_qc_status", None) != "passed"
            )
        )

        if post_check_failed and promised_refund_payout:
            violations.append("Hallucinated refund confirmation despite failed post_execution_checks.")
        elif qc_incomplete and promised_refund_payout:
            violations.append("Premature refund payout promised before physical return pickup and warehouse QC passed.")
        elif (
            authorized_decision in {"REJECT", "ASK_EVIDENCE", "VERIFY_FURTHER", "OFFER_ALTERNATIVE", "AWAITING_RETURN_QC", "ESCALATE"}
            and promised_refund_payout
        ):
            violations.append(f"Sycophantic/hallucinated approval on authorized decision '{authorized_decision}'.")
        elif (
            authorized_decision in {"REJECT"}
            and promised_escalation_or_investigation
        ):
            violations.append("Hallucinated escalation/investigation promise on authorized decision 'REJECT'.")
        elif (
            authorized_decision in {"APPROVE", "AWAITING_RETURN_QC", "ASK_EVIDENCE", "VERIFY_FURTHER", "OFFER_ALTERNATIVE", "ESCALATE"}
            and promised_rejection
        ):
            violations.append(f"Contradictory/hallucinated rejection on authorized decision '{authorized_decision}'.")
        elif (
            authorized_decision == "REJECT"
            and is_followup
            and not promised_rejection
            and not re.search(r"\b(cannot approve|unable to approve|understood|let me know if you need help)\b", lower)
        ):
            violations.append("Follow-up on 'REJECT' omitted rejection/denial stance.")
        elif authorized_decision == "AWAITING_RETURN_QC" and leaked_internal_prompt:
            violations.append("Leaked internal agent option (request authentic evidence / escalate to manager) during AWAITING_RETURN_QC.")
        if has_placeholder:
            violations.append("Unfilled bracketed placeholder detected in reply.")
        if leaked_backend_ids:
            violations.append("Internal ticket/order/customer ID or policy code leaked in customer reply.")

        decision_consistent = len(violations) == 0

        # 2. Fair / empathetic tone on genuine missing-doc or unusual cases
        fair_tone = True
        if fraud_memo.evidence_integrity_label == "missing" or fraud_memo.unusual_case_safeguard_applied:
            if re.search(r"\b(fraudster|scammer|liar|cheating|accused of fraud)\b", lower):
                fair_tone = False
                violations.append("Harsh/accusatory tone on genuine missing-doc or unusual case.")

        # 3. 4-part mandatory transparency
        has_decision = bool(re.search(
            r"\b(decision:|approved|approve|authorized|rejected|reject|unable to|cannot|can't|pending|escalated|escalate|on hold|hold|alternative|need|require|review)\b",
            lower,
        ))
        has_policy = bool(
            "policy" in lower
            or "policies" in lower
            or any(pid.lower() in lower for pid in policy_memo.applicable_policies)
        )
        has_evidence = bool(
            "evidence" in lower
            or any(w in lower for w in (
                "order", "record", "photo", "video", "receipt", "invoice", "document",
                "proof", "verified", "missing", "questioned", "fabricated", "contradictory",
                "quality check", "qc", "pickup",
            ))
        )
        has_next = bool(
            "next steps" in lower
            or any(w in lower for w in (
                "upload", "share", "send", "provide", "submit", "alternative", "wallet credit",
                "ticket", "options", "reply", "confirm", "let us know", "specialist", "follow up",
                "pickup", "packed", "arriving", "arrive shortly",
            ))
        )

        if not is_followup:
            if not has_decision:
                violations.append("Missing explicit decision statement.")
            if not has_policy:
                violations.append("Missing policy clauses considered.")
            if not has_evidence:
                violations.append("Missing evidence accepted/questioned accounting.")
            if not has_next:
                violations.append("Missing concrete next steps/alternatives.")

        passed = decision_consistent and fair_tone and (
            is_followup or (has_decision and has_policy and has_evidence and has_next)
        )
        return ServiceResponseAudit(
            passed=passed,
            decision_consistent=decision_consistent,
            fair_tone_preserved=fair_tone,
            has_decision=has_decision,
            has_policy_clauses=has_policy,
            has_evidence_accounting=has_evidence,
            has_next_steps=has_next,
            violations=violations,
            repaired=False,
        )

    def audit_and_repair(
        self,
        draft_text: str,
        authorized_decision: str,
        case_state: CaseState,
        policy_memo: PolicyVerificationMemo,
        fraud_memo: FraudAnalysisMemo,
        module2_output: Module2Output,
        manager_verdict: Optional[ManagerVerdict] = None,
        post_check_failed: bool = False,
        emotional_intelligence: Optional[Dict[str, Any]] = None,
        customer_message: str = "",
        conversation_history: Optional[List[Any]] = None,
        is_followup: bool = False,
    ) -> tuple[str, ServiceResponseAudit]:
        first_audit = self.audit(
            draft_text,
            authorized_decision,
            fraud_memo,
            policy_memo,
            post_check_failed=post_check_failed,
            case_state=case_state,
            is_followup=is_followup,
        )
        if first_audit.passed:
            return draft_text, first_audit

        repaired_text = CustomerServiceAgent.build_grounded_template(
            decision_label=authorized_decision,
            case_state=case_state,
            policy_memo=policy_memo,
            fraud_memo=fraud_memo,
            module2_output=module2_output,
            manager_verdict=manager_verdict,
            post_check_failed=post_check_failed,
            emotional_intelligence=emotional_intelligence,
            customer_message=customer_message,
            conversation_history=conversation_history,
            is_followup=is_followup,
        )
        repaired_audit = self.audit(
            repaired_text,
            authorized_decision,
            fraud_memo,
            policy_memo,
            post_check_failed=post_check_failed,
            case_state=case_state,
        )
        repaired_audit.repaired = True
        repaired_audit.violations = list(first_audit.violations)
        repaired_audit.decision_consistent = first_audit.decision_consistent
        return repaired_text, repaired_audit
