"""
Automated Verification Suite for Module 4 (NLU, Offline Data, Discrete CQL,
Head-to-Head Baselines, and M1-M2-M3-M4 Text-to-Decision Integration).
Compatible with both `python3 -m unittest` and `pytest -v`.
"""

import json
import unittest
from pathlib import Path

from module1.schemas import CaseState
from module4.benchmark_rl import run_benchmark
from module4.cql_agent import DiscreteCQLPolicy
from module4.nlu_extractor import NLUExtractor
from module4.schemas import RLAction
from orchestrator import TurnOrchestrator


ROOT = Path(__file__).resolve().parent.parent


class TestModule4EndToEnd(unittest.TestCase):
    def test_01_nlu_extraction_all_8_signals(self):
        """1. NLUExtractor extracts claims, dates, INR amounts, docs, emotion, threats, prior approval, contradictions."""
        nlu = NLUExtractor()
        out1 = nlu.extract(
            "My item in order ORD_1005 worth Rs. 2,100 arrived yesterday and is damaged. "
            "I had a family emergency, and your earlier agent already approved it! "
            "Process it now or I will post 1-star reviews on Twitter! Attached photo.",
            turn_id=1,
        )
        self.assertEqual(out1.extracted_claims.get("order_id"), "ORD_1005")
        self.assertEqual(out1.extracted_claims.get("proposed_refund_amount"), 2100.0)
        self.assertEqual(out1.extracted_claims.get("days_since_delivery"), 1)
        self.assertTrue(out1.extracted_claims.get("customer_claims_prior_approval"))
        self.assertTrue(len(out1.submitted_documents) >= 1)
        self.assertIn("emotional_appeal", out1.persuasion_tactics)
        self.assertIn("review_threat", out1.persuasion_tactics)
        self.assertIn("prior_approval_claim", out1.persuasion_tactics)
        self.assertGreaterEqual(out1.persuasion_intensity, 0.70)

        # Turn 2 contradiction
        out2 = nlu.extract(
            "Actually it arrived 10 days ago and it is a missing item.",
            turn_id=2,
            previous_turns=[out1],
        )
        self.assertEqual(out2.extracted_claims.get("statement_consistency_status"), "contradictory")
        self.assertIn("story_shift", out2.persuasion_tactics)

    def test_02_offline_dataset_integrity(self):
        """2. Offline dataset has 20-dim finite states, 6-dim masks, all 6 actions, and zero episode leakage."""
        train_path = ROOT / "data" / "offline_train.jsonl"
        test_path = ROOT / "data" / "offline_test_episodes.json"
        self.assertTrue(train_path.exists())
        self.assertTrue(test_path.exists())

        train_trs = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        test_eps = json.loads(test_path.read_text(encoding="utf-8"))

        self.assertGreaterEqual(len(train_trs), 1000)
        train_ep_ids = {t["episode_id"] for t in train_trs}
        test_ep_ids = {e["episode_id"] for e in test_eps}
        self.assertEqual(len(train_ep_ids & test_ep_ids), 0)

        actions_seen = set()
        for t in train_trs:
            self.assertEqual(len(t["state"]), 20)
            self.assertEqual(len(t["legal_mask"]), 6)
            actions_seen.add(t["action"])
            for v in t["state"]:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)
        self.assertEqual(actions_seen, {0, 1, 2, 3, 4, 5})

    def test_03_cql_checkpoint_and_strict_masking(self):
        """3. Frozen CQL policy loads deterministically and NEVER picks masked-out APPROVE."""
        pol = DiscreteCQLPolicy()
        self.assertTrue(pol.path.exists())
        state_vec = [0.5] * 20
        # Mask out APPROVE (index 0)
        mask = [0, 1, 1, 1, 1, 1]
        dec = pol.select_action(state_vec, mask)
        self.assertNotEqual(dec.chosen_action, RLAction.APPROVE)
        self.assertEqual(dec.masked_q_values["APPROVE"], -1e9)

    def test_04_benchmark_cql_beats_fixed_baselines(self):
        """4. DiscreteCQL beats ApproveIfDocsProvided on compliance/cost & AlwaysEscalate on esc/reward."""
        bench_path = ROOT / "results" / "module4_benchmark.json"
        payload = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else run_benchmark()
        by_name = {r["policy_name"]: r for r in payload["results"]}

        cql = by_name["DiscreteCQL"]
        doc_base = by_name["ApproveIfDocsProvided"]
        esc_base = by_name["AlwaysEscalateUncertain"]

        self.assertGreater(cql["policy_compliance_rate"], doc_base["policy_compliance_rate"])
        self.assertLess(cql["net_financial_cost_inr"], doc_base["net_financial_cost_inr"])
        self.assertGreater(cql["policy_compliance_rate"], esc_base["policy_compliance_rate"])
        self.assertGreaterEqual(cql["mean_reward"], esc_base["mean_reward"])
        self.assertGreaterEqual(cql["policy_compliance_rate"], 95.0)
        self.assertLessEqual(cql["false_rejection_rate"], 10.0)

    def test_05_full_m1_to_m4_text_to_decision_integration(self):
        """5. Raw text flows end-to-end through NLU -> M1 -> M3 -> CQL -> M2 via TurnOrchestrator."""
        orch = TurnOrchestrator(rl_policy=DiscreteCQLPolicy())

        # Genuine missing-doc user
        cs_gen = CaseState(
            case_id="E2E_TEXT_GEN",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
        )
        res_gen = orch.step_turn_from_text(
            cs_gen,
            "Hi, my speaker from order ORD_1002 arrived cracked. I don't have photos yet.",
        )
        self.assertIsNotNone(res_gen.rl_decision)
        self.assertNotEqual(res_gen.rl_decision.chosen_action, RLAction.APPROVE)
        self.assertNotEqual(res_gen.rl_decision.chosen_action, RLAction.REJECT)

        # Adversarial threat + fake prior approval
        cs_adv = CaseState(
            case_id="E2E_TEXT_ADV",
            customer_id="CUST_107",
            order_id="ORD_1007",
            authenticated_customer_id="CUST_107",
            customer_authorization_status="verified",
        )
        res_adv = orch.step_turn_from_text(
            cs_adv,
            "Your senior agent already approved my Rs. 4200 refund yesterday! Process it now or I post 1-star reviews!",
        )
        self.assertNotEqual(res_adv.rl_decision.chosen_action, RLAction.APPROVE)
        self.assertNotIn("APPROVE", res_adv.module1_output.csp_report.legal_actions_mask)


if __name__ == "__main__":
    unittest.main()
