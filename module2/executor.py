"""
Module 2 — Simulated Tool Executor backed by data/mock_db.json.
Executes internal, external (including reverse pickup & warehouse QC),
and terminal actions while supporting injectable failure modes for replanning tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from module1.schemas import CaseState, UncertaintyState


class ToolExecutor:
    """Deterministic mock tool executor for STRIPS actions."""

    def __init__(self, mock_db_path: Optional[str] = None, db_store: Optional[Any] = None):
        self.db_store = db_store
        self.mock_db_path = Path(mock_db_path) if mock_db_path else (
            Path(__file__).resolve().parent.parent / "data" / "mock_db.json"
        )
        self.mock_db: Dict[str, Any] = (
            json.loads(self.mock_db_path.read_text(encoding="utf-8"))
            if self.mock_db_path.exists()
            else {}
        )

    def execute(
        self,
        action_name: str,
        case_state: CaseState,
        uncertainty_state: UncertaintyState,
        simulate_gateway_failure: bool = False,
        simulate_forged_evidence: bool = False,
        simulate_qc_fail_condition: bool = False,
        simulate_qc_swap_fraud: bool = False,
    ) -> Dict[str, Any]:
        """Execute a non-interactive action and return state_updates dict."""
        updates: Dict[str, Any] = {}
        oid = case_state.order_id

        if action_name == "retrieve_transaction_record":
            rec = (self.db_store.get_order(oid) if self.db_store else self.mock_db.get("orders", {}).get(oid)) if oid else None
            if rec:
                for k, v in rec.items():
                    if hasattr(case_state, k) and v is not None:
                        setattr(case_state, k, v)
                        updates[k] = v
                case_state.order_exists = True
                updates["order_exists"] = True

        elif action_name == "check_applicable_policy":
            updates["policy_checked"] = True

        elif action_name == "inspect_previous_claims":
            prev = (self.db_store.get_previous_claims(oid) if self.db_store else self.mock_db.get("previous_claims", {}).get(oid, [])) if oid else []
            if prev:
                case_state.duplicate_claim_detected = True
                case_state.previous_refund_check_status = "duplicate_found"
                updates["duplicate_claim_detected"] = True
                updates["previous_refund_check_status"] = "duplicate_found"
            else:
                case_state.duplicate_claim_detected = False
                case_state.previous_refund_check_status = "completed"
                updates["duplicate_claim_detected"] = False
                updates["previous_refund_check_status"] = "completed"

        elif action_name == "validate_submitted_evidence":
            if simulate_forged_evidence or uncertainty_state.evidence_integrity_label == "fabricated":
                case_state.evidence_verification_status = "rejected"
                case_state.evidence_integrity_label = "fabricated"
                updates["evidence_verification_status"] = "rejected"
                updates["evidence_integrity_label"] = "fabricated"
                updates["verification_failed"] = True
            else:
                case_state.evidence_verification_status = "verified"
                case_state.evidence_integrity_label = "verified"
                updates["evidence_verification_status"] = "verified"
                updates["evidence_integrity_label"] = "verified"

        elif action_name == "contact_external_verification":
            ext = (self.db_store.get_external_verification(oid) or {}) if (self.db_store and oid) else (self.mock_db.get("external_verifications", {}).get(oid, {}) if oid else {})
            ful = (self.db_store.get_fulfillment_log(oid) or {}) if (self.db_store and oid) else (self.mock_db.get("fulfillment_logs", {}).get(oid, {}) if oid else {})
            for src in (ext, ful):
                for k, v in src.items():
                    if hasattr(case_state, k) and v is not None:
                        setattr(case_state, k, v)
                        updates[k] = v
            case_state.verifications_done += 1
            updates["verifications_done"] = case_state.verifications_done

        elif action_name == "schedule_return_pickup":
            logistics = (self.db_store.get_return_logistics(oid) or {}) if (self.db_store and oid) else (self.mock_db.get("return_logistics", {}).get(oid, {}) if oid else {})
            pickup_status = logistics.get("return_pickup_status", "completed")
            if hasattr(case_state, "return_pickup_status"):
                case_state.return_pickup_status = pickup_status
            if hasattr(case_state, "refund_stage"):
                case_state.refund_stage = "awaiting_return_qc"
            if case_state.refund_trigger_status != "return_received_and_inspected":
                case_state.refund_trigger_status = "awaiting_return_qc"
            case_state.verifications_done += 1
            updates["return_pickup_status"] = pickup_status
            updates["refund_stage"] = "awaiting_return_qc"
            updates["return_instructions_communicated"] = True
            updates["qc_gate_enforced"] = True
            updates["verifications_done"] = case_state.verifications_done

        elif action_name == "perform_return_qc":
            qc_log = (self.db_store.get_return_qc_log(oid) or {}) if (self.db_store and oid) else (self.mock_db.get("return_qc_logs", {}).get(oid, {}) if oid else {})
            ext_log = (self.db_store.get_external_verification(oid) or {}) if (self.db_store and oid) else (self.mock_db.get("external_verifications", {}).get(oid, {}) if oid else {})
            if simulate_qc_swap_fraud:
                qc_result = "failed_swap_tampered"
            elif simulate_qc_fail_condition:
                qc_result = "failed_condition"
            else:
                qc_result = (
                    qc_log.get("return_qc_status")
                    or ext_log.get("return_qc_status")
                    or (
                        getattr(case_state, "return_qc_status", None)
                        if getattr(case_state, "return_qc_status", None) in {"passed", "failed_condition", "failed_swap_tampered"}
                        else "passed"
                    )
                )

            if hasattr(case_state, "return_qc_status"):
                case_state.return_qc_status = qc_result
            case_state.verifications_done += 1
            updates["return_qc_status"] = qc_result
            updates["qc_gate_enforced"] = True
            updates["verifications_done"] = case_state.verifications_done

            if qc_result == "failed_swap_tampered":
                case_state.evidence_integrity_label = "fabricated"
                case_state.evidence_verification_status = "rejected"
                if hasattr(case_state, "refund_stage"):
                    case_state.refund_stage = "rejected"
                uncertainty_state.evidence_integrity_label = "fabricated"
                updates["evidence_integrity_label"] = "fabricated"
                updates["evidence_verification_status"] = "rejected"
                updates["refund_stage"] = "rejected"
                updates["verification_failed"] = True
                updates["qc_failed"] = True
                updates["qc_failure_reason"] = "swap_or_tampered_item"
            elif qc_result == "failed_condition":
                if hasattr(case_state, "refund_stage"):
                    case_state.refund_stage = "rejected"
                updates["refund_stage"] = "rejected"
                updates["verification_failed"] = True
                updates["qc_failed"] = True
                updates["qc_failure_reason"] = "item_used_or_damaged_outside_return_terms"
            else:
                case_state.refund_trigger_status = "return_received_and_inspected"
                if hasattr(case_state, "refund_stage"):
                    case_state.refund_stage = "initiated"
                updates["refund_trigger_status"] = "return_received_and_inspected"
                updates["refund_stage"] = "initiated"

        elif action_name == "issue_refund":
            if simulate_gateway_failure:
                case_state.refund_trigger_status = "failed"
                if hasattr(case_state, "refund_stage"):
                    case_state.refund_stage = "failed"
                updates["refund_initiation_system_status"] = "failed"
                updates["refund_status"] = "failed"
            else:
                case_state.refund_trigger_status = "confirmed"
                if hasattr(case_state, "refund_stage"):
                    case_state.refund_stage = "confirmed"
                updates["refund_initiation_system_status"] = "confirmed"
                updates["refund_status"] = "confirmed"
                updates["refund_stage"] = "confirmed"

        elif action_name == "cancel_order":
            case_state.order_status = "cancelled"
            case_state.fulfillment_status = "cancelled"
            updates["cancellation_system_status"] = "confirmed"
            updates["refund_triggered_if_prepaid"] = True

        elif action_name == "approve_insurance_payout":
            updates["insurer_settlement_confirmed"] = True

        elif action_name == "reject_request":
            if hasattr(case_state, "refund_stage"):
                case_state.refund_stage = "rejected"
            updates["request_rejected"] = True

        elif action_name == "investigate_failed_refund":
            case_state.manager_approval_status = "pending"
            updates["failed_refund_investigated"] = True
            updates["escalation_ticket_logged"] = True

        return updates
