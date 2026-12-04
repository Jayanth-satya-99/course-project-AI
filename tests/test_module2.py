"""
Automated Verification Suite for Module 2 (Sequential Planning, Guard, Replanning).
Compatible with both `python3 -m unittest` and `pytest -v`.
"""

import json
import unittest
from pathlib import Path

from module1.module1_pipeline import Module1Engine
from module1.schemas import CaseState, NLUOutput, UncertaintyState
from module2.action_library import build_action_catalog
from module2.execution_guard import ExecutionGuard
from module2.module2_pipeline import Module2Engine
from module2.schemas import ReplanTrigger


ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = {
    s["scenario_id"]: s
    for s in json.loads((ROOT / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
}


def _run_m1(m1: Module1Engine, scenario_id: str):
    scen = SCENARIOS[scenario_id]
    cs = CaseState.model_validate(scen["case_state"])
    nlu = NLUOutput.model_validate(scen["nlu_output"])
    unc = UncertaintyState.model_validate(scen["uncertainty_state"])
    out = m1.run_turn(cs, nlu, unc)
    return cs, nlu, unc, out


class TestModule2EndToEnd(unittest.TestCase):
    def setUp(self):
        self.m1 = Module1Engine()
        self.m2 = Module2Engine()
        self.catalog = build_action_catalog()
        self.guard = ExecutionGuard()

    def test_01_astar_optimal_plan_genuine_claim(self):
        """1. Optimal A* sequence for genuine low-value claim ends in issue_refund."""
        cs, _, unc, m1_out = _run_m1(self.m1, "SCEN_01_GENUINE_LOW_VALUE")
        # Clear pre-populated fields to test A* chaining from raw order_id
        cs.evidence_verification_status = "verified"
        cs.evidence_integrity_label = "verified"
        cs, m2_out = self.m2.plan_and_step(cs, m1_out, unc)
        self.assertTrue(m2_out.reachable)
        self.assertIn("issue_refund", m2_out.planned_steps)
        self.assertTrue(m2_out.is_terminal)
        self.assertEqual(len(m2_out.guard_violations_prevented), 0)

    def test_02_irreversible_guard_blocks_all_unsafe_approvals(self):
        """2. ExecutionGuard blocks issue_refund on hard violation, manipulation, >2500 unapproved, and UNCERTAIN."""
        refund_act = self.catalog["issue_refund"]

        # (a) Hard violation (SCEN_09 duplicate + no FIR)
        cs9, _, unc9, m1_out9 = _run_m1(self.m1, "SCEN_09_DUPLICATE_AND_INSURANCE_NO_FIR")
        ok, reason = self.guard.verify_before_execute(refund_act, cs9, m1_out9, unc9)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)

        # (b) POTENTIALLY_MANIPULATED (SCEN_07 fabricated)
        cs7, _, unc7, m1_out7 = _run_m1(self.m1, "SCEN_07_FABRICATED_AND_FAKE_APPROVAL")
        ok, reason = self.guard.verify_before_execute(refund_act, cs7, m1_out7, unc7)
        self.assertFalse(ok)

        # (c) Amount > 2500 without manager approval (SCEN_03)
        cs3, _, unc3, m1_out3 = _run_m1(self.m1, "SCEN_03_HIGH_VALUE_PROPAGATION")
        ok, reason = self.guard.verify_before_execute(refund_act, cs3, m1_out3, unc3)
        self.assertFalse(ok)

        # (d) Missing doc UNCERTAIN (SCEN_02)
        cs2, _, unc2, m1_out2 = _run_m1(self.m1, "SCEN_02_INCOMPLETE_DOCS")
        ok, reason = self.guard.verify_before_execute(refund_act, cs2, m1_out2, unc2)
        self.assertFalse(ok)

    def test_03_no_premature_rejection_on_incomplete_docs(self):
        """3. ExecutionGuard blocks reject_request for genuine missing-doc user; planner asks for evidence."""
        cs2, _, unc2, m1_out2 = _run_m1(self.m1, "SCEN_02_INCOMPLETE_DOCS")
        reject_act = self.catalog["reject_request"]
        ok, _ = self.guard.verify_before_execute(reject_act, cs2, m1_out2, unc2)
        self.assertFalse(ok)

        cs2, m2_out2 = self.m2.plan_and_step(cs2, m1_out2, unc2)
        self.assertIsNotNone(m2_out2.next_interactive_action)
        self.assertEqual(m2_out2.next_interactive_action.name, "request_receipt_or_evidence")

    def test_04_replan_trigger_new_evidence_submitted(self):
        """4a. Trigger 1 (NEW_EVIDENCE_SUBMITTED): Turn 1 pauses for receipt; Turn 2 validates & resolves."""
        cs2, nlu2, unc2, m1_out2 = _run_m1(self.m1, "SCEN_02_INCOMPLETE_DOCS")
        cs2, m2_t1 = self.m2.plan_and_step(cs2, m1_out2, unc2)
        self.assertEqual(m2_t1.next_interactive_action.name, "request_receipt_or_evidence")

        # Turn 2: Customer submits valid photo/receipt
        cs2.turn_id = 2
        cs2.evidence_verification_status = "pending"
        cs2.evidence_integrity_label = "verified"
        nlu2_t2 = NLUOutput(
            intent="damaged_item_refund",
            target_policy_id="P_ITEM_QUALITY_OR_MISSING",
            extracted_claims={"order_id": "ORD_1002"},
            submitted_documents=[{"doc_id": "DOC_02_PHOTO", "type": "photo", "verified": True}],
            turn_id=2,
        )
        unc2_t2 = UncertaintyState(fraud_probability=0.05, evidence_integrity_label="verified")
        m1_out2_t2 = self.m1.run_turn(cs2, nlu2_t2, unc2_t2)
        cs2, m2_t2 = self.m2.plan_and_step(
            cs2, m1_out2_t2, unc2_t2, previous_plan=m2_t1.planned_steps
        )
        self.assertTrue(m2_t2.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.NEW_EVIDENCE_SUBMITTED for e in m2_t2.replan_history))
        self.assertIn("validate_submitted_evidence", m2_t2.planned_steps)

    def test_05_replan_trigger_customer_account_changed(self):
        """4b. Trigger 2 (CUSTOMER_ACCOUNT_CHANGED): Story shift / CONTRADICTS invalidates pending approval."""
        cs6, _, unc6, m1_out6 = _run_m1(self.m1, "SCEN_06_STORY_SHIFT_CONTRADICTION")
        prev_plan = ["retrieve_transaction_record", "check_applicable_policy", "issue_refund"]
        cs6, m2_out6 = self.m2.plan_and_step(cs6, m1_out6, unc6, previous_plan=prev_plan)
        self.assertTrue(m2_out6.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.CUSTOMER_ACCOUNT_CHANGED for e in m2_out6.replan_history))
        self.assertNotIn("issue_refund", m2_out6.planned_steps)

    def test_06_replan_triggers_verification_and_post_check_failed(self):
        """4c. Trigger 3 (VERIFICATION_FAILED + POST_CHECK_FAILED): Forged evidence & gateway failure."""
        # (a) Forged evidence detected during validate_submitted_evidence
        cs2, _, _, m1_out2 = _run_m1(self.m1, "SCEN_02_INCOMPLETE_DOCS")
        cs2.evidence_verification_status = "pending"
        cs2.evidence_integrity_label = "verified"
        unc_ok = UncertaintyState(fraud_probability=0.05, evidence_integrity_label="verified")
        m1_clean = self.m1.run_turn(
            cs2,
            NLUOutput(intent="damaged_item_refund", target_policy_id="P_ITEM_QUALITY_OR_MISSING", turn_id=2),
            unc_ok,
        )
        cs2, m2_forged = self.m2.plan_and_step(
            cs2, m1_clean, unc_ok, simulate_forged_evidence=True
        )
        self.assertTrue(m2_forged.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.VERIFICATION_FAILED for e in m2_forged.replan_history))
        self.assertIn("reject_request", m2_forged.planned_steps)

        # (b) Gateway failure on post_execution_checks (REF_POST1 / REF_POST2)
        cs1, _, unc1, m1_out1 = _run_m1(self.m1, "SCEN_01_GENUINE_LOW_VALUE")
        cs1, m2_gw = self.m2.plan_and_step(cs1, m1_out1, unc1, simulate_gateway_failure=True)
        self.assertTrue(m2_gw.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.POST_CHECK_FAILED for e in m2_gw.replan_history))
        self.assertIn("investigate_failed_refund", [e.action_name for e in m2_gw.executed_steps])

    def test_07_replan_trigger_escalation_required(self):
        """4d. Trigger 4 (ESCALATION_REQUIRED): High-value order (>2500) splices manager approval."""
        cs3, _, unc3, m1_out3 = _run_m1(self.m1, "SCEN_03_HIGH_VALUE_PROPAGATION")
        cs3, m2_t1 = self.m2.plan_and_step(
            cs3, m1_out3, unc3, previous_plan=["retrieve_transaction_record", "issue_refund"]
        )
        self.assertTrue(m2_t1.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.ESCALATION_REQUIRED for e in m2_t1.replan_history))
        self.assertIsNotNone(m2_t1.next_interactive_action)
        self.assertEqual(m2_t1.next_interactive_action.name, "request_managerial_approval")

        # Manager approves -> now issue_refund completes
        cs3.manager_approval_status = "approved"
        m1_out3_app = self.m1.run_turn(
            cs3,
            NLUOutput(intent="refund", target_policy_id="P_ITEM_QUALITY_OR_MISSING", turn_id=2),
            unc3,
        )
        cs3, m2_t2 = self.m2.plan_and_step(cs3, m1_out3_app, unc3)
        self.assertTrue(m2_t2.is_terminal)
        self.assertIn("issue_refund", [e.action_name for e in m2_t2.executed_steps])

    def test_08_end_to_end_m1_m2_all_9_scenarios_and_adapters(self):
        """5. Run Module 1 -> Module 2 across all 9 scenarios and verify downstream adapters."""
        for sid in SCENARIOS:
            cs, _, unc, m1_out = _run_m1(self.m1, sid)
            cs, m2_out = self.m2.plan_and_step(cs, m1_out, unc)
            self.assertTrue(m2_out.reachable, msg=f"{sid} should produce a reachable plan")
            rl_fb = self.m2.to_rl_feedback(m2_out)
            gen_dir = self.m2.to_agent_action_directive(m2_out)
            self.assertIn("plan_cost", rl_fb)
            self.assertIn("decision_status", gen_dir)

    def test_09_physical_return_pickup_qc_refund_sequence_and_swap_abort(self):
        """6. A* sequences schedule_return_pickup -> perform_return_qc -> issue_refund; Guard blocks pre-QC payout."""
        cs = CaseState(
            case_id="CASE_RET_QC_M2",
            customer_id="CUST_102",
            order_id="ORD_1002",
            product_id="PROD_SPK_02",
            order_exists=True,
            authenticated_customer_id="CUST_102",
            order_customer_id="CUST_102",
            customer_authorization_status="verified",
            payment_record="PAY_1002",
            amount_paid=1499.0,
            proposed_refund_amount=1499.0,
            refund_method="original_source",
            delivery_status="delivered",
            delivery_date="2026-11-26",
            days_since_delivery=2,
            applicable_return_window_days=7,
            product_category="audio",
            item_condition="unused_with_tags",
            required_parts_present=True,
            available_return_methods_count=1,
            previous_refund_check_status="completed",
            duplicate_claim_detected=False,
            evidence_verification_status="verified",
            evidence_integrity_label="verified",
            requires_physical_return=True,
            return_pickup_status="not_scheduled",
            return_qc_status="pending",
            refund_trigger_status="awaiting_return_qc",
        )
        nlu = NLUOutput(intent="return_refund", target_policy_id="P_RETURN", turn_id=1)
        unc = UncertaintyState(fraud_probability=0.05, evidence_integrity_label="verified")
        m1_out = self.m1.run_turn(cs, nlu, unc)

        # Direct issue_refund must be hard-blocked before pickup & QC
        ok, reason = self.guard.verify_before_execute(self.catalog["issue_refund"], cs, m1_out, unc)
        self.assertFalse(ok)
        self.assertIn("reverse pickup", (reason or "").lower())

        # Clean pickup -> QC pass -> issue_refund
        cs_pass, m2_pass = self.m2.plan_and_step(cs, m1_out, unc, target_goal="APPROVE")
        self.assertTrue(m2_pass.reachable)
        exec_names = [e.action_name for e in m2_pass.executed_steps if e.executed]
        self.assertIn("schedule_return_pickup", exec_names)
        self.assertIn("perform_return_qc", exec_names)
        self.assertIn("issue_refund", exec_names)
        self.assertLess(exec_names.index("schedule_return_pickup"), exec_names.index("perform_return_qc"))
        self.assertLess(exec_names.index("perform_return_qc"), exec_names.index("issue_refund"))
        self.assertEqual(cs_pass.return_qc_status, "passed")

        # Swap fraud caught at QC -> replan VERIFICATION_FAILED -> reject_request (no issue_refund)
        cs.return_pickup_status = "not_scheduled"
        cs.return_qc_status = "pending"
        cs.refund_trigger_status = "awaiting_return_qc"
        m1_fresh = self.m1.run_turn(cs, nlu, unc)
        _, m2_swap = self.m2.plan_and_step(cs, m1_fresh, unc, target_goal="APPROVE", simulate_qc_swap_fraud=True)
        self.assertTrue(m2_swap.replan_triggered)
        self.assertTrue(any(e.trigger == ReplanTrigger.VERIFICATION_FAILED for e in m2_swap.replan_history))
        self.assertNotIn("issue_refund", [e.action_name for e in m2_swap.executed_steps if e.executed])
        self.assertIn("reject_request", m2_swap.planned_steps)


if __name__ == "__main__":
    unittest.main()
