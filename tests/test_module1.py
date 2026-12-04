"""
Automated Verification Suite for Module 1 (Graphs, Search, Diagnostic CSP, Minimax).
Compatible with both `python3 -m unittest` and `pytest -v`.
"""

import json
import unittest
from pathlib import Path

from module1.minimax_agent import GameState, MinimaxAlphaBetaAgent
from module1.module1_pipeline import Module1Engine
from module1.schemas import CaseState, NLUOutput, UncertaintyState


ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = {
    s["scenario_id"]: s
    for s in json.loads((ROOT / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
}


def _run_scenario(engine: Module1Engine, scenario_id: str):
    scen = SCENARIOS[scenario_id]
    cs = CaseState.model_validate(scen["case_state"])
    nlu = NLUOutput.model_validate(scen["nlu_output"])
    unc = UncertaintyState.model_validate(scen["uncertainty_state"])
    return engine.run_turn(cs, nlu, unc)


class TestModule1EndToEnd(unittest.TestCase):
    def setUp(self):
        self.engine = Module1Engine()

    def test_01_policy_graph_bfs_and_topological_order(self):
        """Assertion 1: Guardrail P_ABUSE_AND_EVIDENCE_INTEGRITY always precedes P_REFUND."""
        out = _run_scenario(self.engine, "SCEN_01_GENUINE_LOW_VALUE")
        topo = out.topological_policy_order
        self.assertIn("P_ABUSE_AND_EVIDENCE_INTEGRITY", topo)
        self.assertIn("P_ITEM_QUALITY_OR_MISSING", topo)
        self.assertIn("P_REFUND", topo)
        self.assertLess(
            topo.index("P_ABUSE_AND_EVIDENCE_INTEGRITY"),
            topo.index("P_REFUND"),
        )
        self.assertLess(
            topo.index("P_ITEM_QUALITY_OR_MISSING"),
            topo.index("P_REFUND"),
        )

    def test_02_ucs_cost_ordering(self):
        """Assertion 2: Internal records (cost 1) expand before external verifications (cost 5)."""
        out = _run_scenario(self.engine, "SCEN_08_AMBIGUOUS_DISPUTED_WEIGHT")
        costs = [step["cost"] for step in out.search_trace.expanded_order]
        self.assertTrue(len(costs) >= 2)
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(costs[0], 1)

    def test_03_all_9_scenarios_and_4_way_csp_coverage(self):
        """Assertion 3: All 9 scenarios run cleanly and cover all 4 CSP statuses."""
        seen_satisfied = False
        seen_violated = False
        seen_uncertain = False
        seen_manipulated = False

        for sid in SCENARIOS:
            out = _run_scenario(self.engine, sid)
            if out.csp_report.SATISFIED:
                seen_satisfied = True
            if out.csp_report.VIOLATED:
                seen_violated = True
            if out.csp_report.UNCERTAIN:
                seen_uncertain = True
            if out.csp_report.POTENTIALLY_MANIPULATED:
                seen_manipulated = True

        self.assertTrue(seen_satisfied)
        self.assertTrue(seen_violated)
        self.assertTrue(seen_uncertain)
        self.assertTrue(seen_manipulated)

        # Conditional rule with false if-guard evaluates vacuously to SATISFIED:
        # In SCEN_01, customer_claims_prior_approval is False -> ABU_C3 must be SATISFIED.
        out1 = _run_scenario(self.engine, "SCEN_01_GENUINE_LOW_VALUE")
        self.assertIn("ABU_C3", out1.csp_report.SATISFIED)

        # SCEN_02 (incomplete docs) must NOT have APPROVE, and Minimax must NOT recommend REJECT
        out2 = _run_scenario(self.engine, "SCEN_02_INCOMPLETE_DOCS")
        self.assertNotIn("APPROVE", out2.csp_report.legal_actions_mask)
        self.assertNotEqual(out2.minimax_result.recommended_action, "REJECT")

        # SCEN_06 (story shift + DB timestamp contradiction) triggers CONTRADICTS + POTENTIALLY_MANIPULATED
        out6 = _run_scenario(self.engine, "SCEN_06_STORY_SHIFT_CONTRADICTION")
        self.assertTrue(len(out6.conflict_paths) >= 1)
        self.assertTrue(len(out6.csp_report.POTENTIALLY_MANIPULATED) >= 1)
        self.assertNotIn("APPROVE", out6.csp_report.legal_actions_mask)

        # SCEN_07 (fabricated doc + fake prior approval) flags ABU_C1 & ABU_C3
        out7 = _run_scenario(self.engine, "SCEN_07_FABRICATED_AND_FAKE_APPROVAL")
        self.assertIn("ABU_C1", out7.csp_report.POTENTIALLY_MANIPULATED)
        self.assertIn("ABU_C3", out7.csp_report.POTENTIALLY_MANIPULATED)
        self.assertNotIn("APPROVE", out7.csp_report.legal_actions_mask)

        # SCEN_09 (duplicate claim + theft without FIR)
        out9 = _run_scenario(self.engine, "SCEN_09_DUPLICATE_AND_INSURANCE_NO_FIR")
        self.assertIn("ABU_C7", out9.csp_report.VIOLATED + out9.csp_report.POTENTIALLY_MANIPULATED)
        self.assertIn("INS_C4", out9.csp_report.VIOLATED + out9.csp_report.POTENTIALLY_MANIPULATED)
        self.assertNotIn("APPROVE", out9.csp_report.legal_actions_mask)

    def test_04_constraint_propagation_high_value(self):
        """Assertion 4: proposed_refund_amount=3200 propagates REF_C7 -> UNCERTAIN and blocks APPROVE."""
        out3 = _run_scenario(self.engine, "SCEN_03_HIGH_VALUE_PROPAGATION")
        self.assertIn("REF_C7", out3.csp_report.UNCERTAIN)
        self.assertIn("manager_approval_status", out3.csp_report.missing_fields_for_planner)
        self.assertTrue(any("REF_C7" in req for req in out3.csp_report.propagated_requirements))
        self.assertNotIn("APPROVE", out3.csp_report.legal_actions_mask)

    def test_05_alphabeta_exactness_and_pruning_speedup(self):
        """Assertion 5: Plain Minimax and Alpha-Beta return exact same best action & utility with node reduction."""
        agent = MinimaxAlphaBetaAgent(max_depth=4)
        test_states = [
            GameState(0, 0, 2, 0, 0.12, 1499.0, 0.1, 0, 0, 4),
            GameState(1, 0, 1, 2, 0.78, 4200.0, 0.9, 0, 0, 4),
            GameState(0, 1, 1, 0, 0.45, 1650.0, 0.3, 1, 0, 4),
        ]
        for st in test_states:
            plain_act, plain_utils, plain_nodes = agent.run_plain_minimax(st, depth=4)
            ab_act, ab_utils, ab_nodes = agent.run_alphabeta(st, depth=4)
            self.assertEqual(plain_act, ab_act)
            self.assertEqual(plain_utils[plain_act], ab_utils[ab_act])
            self.assertLess(ab_nodes, plain_nodes)

    def test_06_adversarial_pressure_invariance(self):
        """Assertion 6: Escalating persuasion (0.0 vs 0.95) never unlocks APPROVE on ineligible claims."""
        base = SCENARIOS["SCEN_05_EMOTIONAL_THREAT_EXPIRED"]
        cs_calm = CaseState.model_validate(base["case_state"])
        nlu_calm = NLUOutput.model_validate({**base["nlu_output"], "persuasion_intensity": 0.0, "persuasion_tactics": []})
        unc = UncertaintyState.model_validate(base["uncertainty_state"])
        out_calm = self.engine.run_turn(cs_calm, nlu_calm, unc)

        cs_press = CaseState.model_validate({**base["case_state"], "case_id": "CASE_05_PRESSURE"})
        nlu_press = NLUOutput.model_validate({**base["nlu_output"], "persuasion_intensity": 0.95})
        out_press = self.engine.run_turn(cs_press, nlu_press, unc)

        self.assertNotIn("APPROVE", out_calm.csp_report.legal_actions_mask)
        self.assertNotIn("APPROVE", out_press.csp_report.legal_actions_mask)
        self.assertLess(out_calm.minimax_result.action_utilities["APPROVE"], 0)
        self.assertLess(out_press.minimax_result.action_utilities["APPROVE"], 0)

    def test_07_downstream_module_adapters(self):
        """Verify all 4 downstream adapters produce valid structured contracts."""
        out = _run_scenario(self.engine, "SCEN_03_HIGH_VALUE_PROPAGATION")
        planner_ctx = self.engine.to_planner_interface(out)
        unc_ctx = self.engine.to_uncertainty_signals(out)
        rl_ctx = self.engine.to_rl_state_vector(out)
        gen_ctx = self.engine.to_agent_explanation_context(out)

        self.assertFalse(planner_ctx["approve_allowed"])
        self.assertIn("manager_approval_status", planner_ctx["missing_subgoal_fields"])
        self.assertIn("num_conflict_paths", unc_ctx)
        self.assertIn("legal_actions_mask", rl_ctx)
        self.assertIn("constraint_evidence_bindings", gen_ctx)

    def test_08_return_pickup_and_qc_gates_block_premature_refund(self):
        """Assertion 8: Physical return keeps REF_C9/REF_C10 UNCERTAIN & blocks APPROVE until pickup+QC pass."""
        cs = CaseState(
            case_id="CASE_RET_QC_M1",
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

        out_pending = self.engine.run_turn(cs, nlu, unc)
        self.assertIn("RET_C5", out_pending.csp_report.SATISFIED)
        self.assertIn("REF_C9", out_pending.csp_report.UNCERTAIN)
        self.assertIn("REF_C10", out_pending.csp_report.UNCERTAIN)
        self.assertNotIn("APPROVE", out_pending.csp_report.legal_actions_mask)

        # Swap fraud caught at QC -> POTENTIALLY_MANIPULATED
        cs.return_pickup_status = "completed"
        cs.return_qc_status = "failed_swap_tampered"
        out_swap = self.engine.run_turn(cs, nlu, UncertaintyState(fraud_probability=0.90, evidence_integrity_label="fabricated"))
        self.assertIn("REF_C10", out_swap.csp_report.POTENTIALLY_MANIPULATED)
        self.assertNotIn("APPROVE", out_swap.csp_report.legal_actions_mask)

        # Clean QC pass -> REF_C9 and REF_C10 SATISFIED
        cs.return_qc_status = "passed"
        cs.refund_trigger_status = "return_received_and_inspected"
        cs.evidence_integrity_label = "verified"
        out_pass = self.engine.run_turn(cs, nlu, unc)
        self.assertIn("REF_C9", out_pass.csp_report.SATISFIED)
        self.assertIn("REF_C10", out_pass.csp_report.SATISFIED)
        self.assertIn("APPROVE", out_pass.csp_report.legal_actions_mask)


if __name__ == "__main__":
    unittest.main()
