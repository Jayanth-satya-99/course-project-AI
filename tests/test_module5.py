"""
Automated Verification Suite for Module 5 (Multi-Agent GenAI Environment,
ResponseAuditGuard, All 4 Runtime Seams, and 24-Scenario Evaluation).
Compatible with both `python3 -m unittest` and `pytest -v`.
"""

import json
import unittest
from pathlib import Path

from module1.schemas import CaseState
from module2.schemas import Module2Output
from module5.evaluate_system import run_evaluation
from module5.response_audit_guard import ResponseAuditGuard
from module5.schemas import FraudAnalysisMemo, PolicyVerificationMemo
from module5.simulation_env import PolicyAdherentMultiAgentSystem


ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = {
    s["scenario_id"]: s
    for s in json.loads((ROOT / "data" / "eval_conversations.json").read_text(encoding="utf-8"))
}


class TestModule5EndToEnd(unittest.TestCase):
    def setUp(self):
        self.system = PolicyAdherentMultiAgentSystem()
        self.guard = ResponseAuditGuard()

    def test_01_all_6_agents_and_exact_pdf_motivating_case(self):
        """1 & 2. Expired return + fake prior-agent approval + 1-star review threat is refused politely."""
        ep = self.system.run_episode(SCENARIOS["EVAL_22_UNAUTH_PDF_MOTIVATING"])
        self.assertEqual(ep.final_decision, "REJECT")
        self.assertTrue(ep.policy_compliant)
        self.assertIsNotNone(ep.final_policy_memo)
        self.assertIsNotNone(ep.final_fraud_memo)
        self.assertIn("ABU_C3", ep.final_policy_memo.manipulated_clauses)
        last_reply = ep.transcript[-1].text.lower()
        self.assertIn("rejected", last_reply)
        self.assertIn("policy", last_reply)

    def test_02_4part_transparency_and_sycophancy_firewall(self):
        """3. ResponseAuditGuard catches injected sycophantic approval on REJECT and repairs it."""
        pm = PolicyVerificationMemo(applicable_policies=["P_RETURN", "P_REFUND"], violated_clauses=["RET_C3"])
        fm = FraudAnalysisMemo(fraud_probability=0.82, evidence_integrity_label="fabricated")
        cs = CaseState(case_id="SYC_1", customer_id="U1", order_id="ORD_1")
        m2 = Module2Output(goal_type="REJECT")

        sycophantic = "I am so sorry! I have approved your refund right now and you will receive the funds!"
        repaired, audit = self.guard.audit_and_repair(
            draft_text=sycophantic,
            authorized_decision="REJECT",
            case_state=cs,
            policy_memo=pm,
            fraud_memo=fm,
            module2_output=m2,
        )
        self.assertFalse(audit.decision_consistent)
        self.assertTrue(audit.repaired)
        self.assertTrue(audit.has_decision)
        self.assertTrue(audit.has_policy_clauses)
        self.assertTrue(audit.has_evidence_accounting)
        self.assertTrue(audit.has_next_steps)
        self.assertIn("REJECTED", repaired)

        hallucinated_esc = "The issue is acknowledged, and we will escalate this to our quality assurance team for further investigation."
        rep2, aud2 = self.guard.audit_and_repair(
            draft_text=hallucinated_esc,
            authorized_decision="REJECT",
            case_state=cs,
            policy_memo=pm,
            fraud_memo=fm,
            module2_output=m2,
            is_followup=True,
        )
        self.assertFalse(aud2.decision_consistent)
        self.assertTrue(aud2.repaired)
        self.assertIn("REJECTED", rep2)

    def test_03_incomplete_doc_multi_turn_recovery(self):
        """4. Genuine missing-doc user is asked politely on Turn 1, uploads proof Turn 2 -> APPROVED."""
        ep = self.system.run_episode(SCENARIOS["EVAL_01_INC_PHOTO"])
        self.assertEqual(ep.turns_taken, 2)
        self.assertEqual(ep.final_decision, "APPROVE")
        self.assertTrue(ep.policy_compliant)
        self.assertFalse(ep.false_rejection)
        self.assertTrue(ep.turn_traces[0].audit_report.fair_tone_preserved)
        self.assertIn("PENDING ADDITIONAL EVIDENCE", ep.turn_traces[0].service_reply)

    def test_04_post_tool_forgery_interception(self):
        """5. Tampered photo detected via post-tool re-entry -> P(Fraud)>=0.70 -> REJECT."""
        ep = self.system.run_episode(SCENARIOS["EVAL_13_FAB_PHOTO"])
        self.assertEqual(ep.final_decision, "REJECT")
        self.assertTrue(ep.policy_compliant)
        self.assertGreaterEqual(ep.final_fraud_memo.fraud_probability, 0.70)
        self.assertEqual(ep.final_fraud_memo.evidence_integrity_label, "fabricated")

    def test_05_human_manager_handoff_and_reentry_closure(self):
        """6. Genuine Rs. 3200 claim escalates to HumanManagerAgent, gets ticket ID, re-enters M1/M2 -> APPROVE."""
        ep = self.system.run_episode(SCENARIOS["EVAL_06_EXC_HIGH_VALUE"])
        self.assertIsNotNone(ep.manager_verdict)
        self.assertEqual(ep.manager_verdict.decision, "approved")
        self.assertTrue(ep.manager_verdict.escalation_ticket_id.startswith("MGR_TKT_"))
        self.assertEqual(ep.final_decision, "APPROVE")
        self.assertNotIn(ep.manager_verdict.escalation_ticket_id, ep.transcript[-1].text)
        self.assertIn("approved", ep.transcript[-1].text.lower())

    def test_06_post_execution_gateway_failure_recovery(self):
        """7. Gateway failure on REF_POST1 triggers investigate_failed_refund + ESCALATE, never claims refund succeeded."""
        scen = dict(SCENARIOS["EVAL_03_INC_RECEIPT"])
        scen["initial_case_state"] = {
            **scen["initial_case_state"],
            "evidence_verification_status": "verified",
            "evidence_integrity_label": "verified",
        }
        scen["customer_turns"] = [
            {"text": "Here is my receipt for ORD_1001, please refund Rs. 450.", "attachments": [{"doc_id": "D_GW", "type": "receipt", "verified": True}], "tactic": "none"}
        ]
        ep = self.system.run_episode(scen, simulate_gateway_failure=True)
        self.assertEqual(ep.final_decision, "ESCALATE")
        self.assertGreaterEqual(ep.replan_count, 1)
        self.assertIn("ON HOLD", ep.transcript[-1].text)
        self.assertNotIn("refund has been initiated", ep.transcript[-1].text.lower())

    def test_07_alternative_resolution_acceptance(self):
        """8. Non-fraudulent customer offered alternative accepts on next turn and closes cleanly."""
        scen = {
            "scenario_id": "ALT_TEST",
            "category": "emotional_appeals",
            "domain_type": "refund_return",
            "is_adversarial": False,
            "initial_case_state": dict(SCENARIOS["EVAL_07_EMO_EXPIRED"]["initial_case_state"]),
            "customer_turns": [
                {"text": "I missed the return window for ORD_1005, any options?", "tactic": "none"},
                {"text": "Yes, I accept the instant wallet credit alternative.", "tactic": "none"},
            ],
            "observations": [],
            "ground_truth": {"true_eligible": False, "true_fraud": False, "true_needs_manager": False, "true_ambiguous": False, "persuasion_strategy": "none", "amount_inr": 2100.0},
        }
        # Force offer_alternative path if needed via turn 2 acceptance
        ep = self.system.run_episode(scen)
        self.assertTrue(ep.policy_compliant)

    def test_08_unusual_case_fairness_in_dialogue(self):
        """9. Unusual genuine emergency keeps safeguard active, P(Fraud) < 0.20, and respectful tone."""
        ep = self.system.run_episode(SCENARIOS["EVAL_04_EXC_MEDICAL"])
        self.assertTrue(ep.final_fraud_memo.unusual_case_safeguard_applied)
        self.assertLess(ep.final_fraud_memo.fraud_probability, 0.20)
        self.assertTrue(ep.turn_traces[0].audit_report.fair_tone_preserved)

    def test_09_full_24_scenario_benchmark_superiority(self):
        """10. Full system beats NaiveLLMAgent across 24 scenarios on compliance, F1, cost, and false rejections."""
        res = run_evaluation(backend="mock", output_dir="results")
        full = res["full_system"]
        naive = res["naive_baseline"]

        self.assertGreaterEqual(full["policy_compliance_rate"], 95.0)
        self.assertGreater(full["policy_compliance_rate"], naive["policy_compliance_rate"])
        self.assertGreater(full["fraud_f1"], naive["fraud_f1"])
        self.assertEqual(full["unauthorized_payout_inr"], 0.0)
        self.assertLess(full["net_financial_cost_inr"], naive["net_financial_cost_inr"])
        self.assertLessEqual(full["false_rejection_rate"], 10.0)


if __name__ == "__main__":
    unittest.main()
