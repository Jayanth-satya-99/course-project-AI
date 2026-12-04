"""
End-to-End Integration Tests for Modules 1 <-> 3 <-> 2 via TurnOrchestrator.
"""

import json
import unittest
from pathlib import Path

from module1.schemas import CaseState, NLUOutput
from orchestrator import TurnOrchestrator


ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = {
    s["scenario_id"]: s
    for s in json.loads((ROOT / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
}


class TestIntegrationM1M2M3(unittest.TestCase):
    def setUp(self):
        self.orch = TurnOrchestrator()

    def test_01_all_9_scenarios_through_turn_orchestrator(self):
        """All 9 scenarios execute end-to-end through M1-A -> M3 -> M1-B -> M2."""
        for sid, scen in SCENARIOS.items():
            cs = CaseState.model_validate(scen["case_state"])
            nlu = NLUOutput.model_validate(scen["nlu_output"])
            res = self.orch.step_turn(cs, nlu)
            self.assertIsNotNone(res.module1_output)
            self.assertIsNotNone(res.module2_output)
            self.assertIsNotNone(res.module3_output)
            self.assertIn("uncertainty_features", res.rl_state_vector)
            self.assertIn("fraud_analysis", res.agent_context)

    def test_02_post_tool_reentry_catches_forged_evidence(self):
        """
        Mid-turn tool discovery of forged evidence re-enters Module 3 (P(Fraud) >= 0.70),
        updates Module 1 CSP (ABU_C1/ABU_C6), blocks issue_refund, and replans to reject_request.
        """
        scen = SCENARIOS["SCEN_02_INCOMPLETE_DOCS"]
        cs = CaseState.model_validate(scen["case_state"])
        cs.case_id = "CASE_FORGED_REENTRY"
        cs.evidence_verification_status = "pending"
        cs.evidence_integrity_label = "weak"
        nlu = NLUOutput(
            intent="damaged_item_refund",
            target_policy_id="P_ITEM_QUALITY_OR_MISSING",
            extracted_claims={"order_id": "ORD_1002", "proposed_refund_amount": 1499.0},
            submitted_documents=[{"doc_id": "DOC_T2", "type": "photo", "verified": False}],
            turn_id=2,
        )
        res = self.orch.step_turn(cs, nlu, simulate_forged_evidence=True)
        self.assertGreaterEqual(res.module3_output.uncertainty_state.fraud_probability, 0.70)
        self.assertEqual(res.module3_output.uncertainty_state.evidence_integrity_label, "fabricated")
        self.assertTrue(
            "ABU_C1" in res.module1_output.csp_report.POTENTIALLY_MANIPULATED
            or "ABU_C1" in res.module1_output.csp_report.VIOLATED
        )
        self.assertNotIn("APPROVE", res.module1_output.csp_report.legal_actions_mask)
        self.assertTrue(res.module2_output.replan_triggered)
        self.assertIn("reject_request", res.module2_output.planned_steps)
        self.assertEqual(len(res.module3_output.belief_history), 2)
        self.assertEqual(res.module3_output.belief_history[-1].phase, "post_tool")

    def test_03_live_post_tool_qc_reentry_pass_and_swap_fraud(self):
        """Live post-tool callback runs M3 Update #2 -> M1 Phase B between perform_return_qc and issue_refund."""
        base_kwargs = dict(
            case_id="INT_RET_QC_PASS",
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

        res_pass = self.orch.step_turn(CaseState(**base_kwargs), nlu, target_goal="APPROVE")
        self.assertIn("perform_return_qc", [e.action_name for e in res_pass.module2_output.executed_steps if e.executed])
        self.assertIn("issue_refund", [e.action_name for e in res_pass.module2_output.executed_steps if e.executed])
        self.assertEqual(res_pass.module3_output.belief_history[-1].phase, "post_tool")
        self.assertLess(res_pass.module3_output.uncertainty_state.fraud_probability, 0.05)

        swap_kwargs = {**base_kwargs, "case_id": "INT_RET_QC_SWAP"}
        res_swap = self.orch.step_turn(CaseState(**swap_kwargs), nlu, target_goal="APPROVE", simulate_qc_swap_fraud=True)
        self.assertNotIn("issue_refund", [e.action_name for e in res_swap.module2_output.executed_steps if e.executed])
        self.assertGreaterEqual(res_swap.module3_output.uncertainty_state.fraud_probability, 0.70)
        self.assertEqual(res_swap.module3_output.uncertainty_state.evidence_integrity_label, "fabricated")
        self.assertTrue(res_swap.module2_output.replan_triggered)


if __name__ == "__main__":
    unittest.main()
