"""
Automated Verification Suite for Module 3 (Bayesian Network, 5-Way Evidence
Classifier, Fraud Similarity, Unusual-Case Fairness Safeguard, Belief Tracking).
Compatible with both `python3 -m unittest` and `pytest -v`.
"""

import unittest

from module1.schemas import CaseState, NLUOutput
from module3.bayesian_model import FraudBayesianNetwork
from module3.evidence_classifier import EvidenceIntegrityClassifier
from module3.module3_pipeline import Module3Engine
from module3.schemas import EvidenceObservation


class TestModule3EndToEnd(unittest.TestCase):
    def setUp(self):
        self.bn = FraudBayesianNetwork()
        self.classifier = EvidenceIntegrityClassifier()
        self.engine = Module3Engine()

    def test_01_bn_structural_validity_and_calibration(self):
        """1. BN check_model passes and key calibration targets hold."""
        self.assertTrue(self.bn.check_model())

        # Clean genuine case
        clean = self.bn.infer({
            "TransactionHistoryRisk": "clean",
            "CaseUnusualness": "common",
            "StatementConsistency": "consistent",
            "DocumentAuthenticity": "authentic",
            "TimestampConsistency": "matched",
            "FraudCaseSimilarity": "low",
            "ExternalSourceReliability": "high",
            "ExternalVerificationOutcome": "supports_claim",
            "InformationCompleteness": "complete",
        })
        self.assertLess(clean["fraud_probability"], 0.05)
        self.assertGreater(clean["eligibility_probability"], 0.90)

        # Genuine missing-doc case
        missing = self.bn.infer({
            "TransactionHistoryRisk": "clean",
            "CaseUnusualness": "common",
            "StatementConsistency": "consistent",
            "DocumentAuthenticity": "missing",
            "TimestampConsistency": "matched",
            "FraudCaseSimilarity": "low",
            "InformationCompleteness": "partial_missing",
        })
        self.assertLess(missing["fraud_probability"], 0.15)

        # Contradictory timestamps + story shift
        contra = self.bn.infer({
            "TransactionHistoryRisk": "moderate",
            "StatementConsistency": "contradictory",
            "TimestampConsistency": "contradictory",
            "FraudCaseSimilarity": "medium",
        })
        self.assertGreaterEqual(contra["fraud_probability"], 0.45)

        # Fabricated doc + refuted by high-reliability source
        fab = self.bn.infer({
            "DocumentAuthenticity": "tampered_fabricated",
            "ExternalSourceReliability": "high",
            "ExternalVerificationOutcome": "refutes_claim",
        })
        self.assertGreaterEqual(fab["fraud_probability"], 0.85)

    def test_02_all_5_evidence_integrity_labels(self):
        """2. EvidenceIntegrityClassifier separates missing, weak, contradictory, fabricated, verified."""
        cs_base = CaseState(case_id="C_EV", customer_id="U1", order_id="ORD_1")

        # missing
        lbl, _, _ = self.classifier.classify(cs_base)
        self.assertEqual(lbl, "missing")

        # weak
        nlu_weak = NLUOutput(
            intent="refund",
            target_policy_id="P_REFUND",
            submitted_documents=[{"doc_id": "D1", "type": "blurry_photo", "verified": False}],
        )
        lbl, _, _ = self.classifier.classify(
            CaseState(case_id="C_EV", customer_id="U1", evidence_verification_status="pending"),
            nlu_output=nlu_weak,
            observations=[EvidenceObservation(source_type="submitted_photo_video_unverified", quality_score=0.35)],
        )
        self.assertEqual(lbl, "weak")

        # contradictory
        lbl, _, _ = self.classifier.classify(
            cs_base,
            module1_signals={"num_conflict_paths": 1},
        )
        self.assertEqual(lbl, "contradictory")

        # fabricated
        lbl, _, _ = self.classifier.classify(
            cs_base,
            observations=[EvidenceObservation(source_type="internal_order_payment_db", metadata_tampered=True)],
        )
        self.assertEqual(lbl, "fabricated")

        # verified
        nlu_ok = NLUOutput(
            intent="refund",
            target_policy_id="P_REFUND",
            submitted_documents=[{"doc_id": "D2", "type": "receipt", "verified": True}],
        )
        lbl, _, _ = self.classifier.classify(
            CaseState(case_id="C_EV", customer_id="U1", evidence_verification_status="verified"),
            nlu_output=nlu_ok,
        )
        self.assertEqual(lbl, "verified")

    def test_03_sequential_multi_turn_belief_updating(self):
        """3. Genuine path lowers P(Fraud); Adversarial path escalates P(Fraud) across turns."""
        # Genuine path
        cs = CaseState(case_id="SEQ_GEN", customer_id="CUST_102", order_id="ORD_1002", claims_last_30_days=0, refund_to_order_ratio=0.05)
        out1 = self.engine.assess_uncertainty(cs, turn_id=1, phase="pre_decision")
        self.assertLess(out1.uncertainty_state.fraud_probability, 0.15)
        self.assertEqual(out1.uncertainty_state.evidence_integrity_label, "missing")

        cs.evidence_verification_status = "verified"
        cs.evidence_integrity_label = "verified"
        nlu2 = NLUOutput(
            intent="damaged_item_refund",
            target_policy_id="P_ITEM_QUALITY_OR_MISSING",
            submitted_documents=[{"doc_id": "D1", "type": "unboxing_photo", "verified": True}],
            turn_id=2,
        )
        out2 = self.engine.assess_uncertainty(
            cs,
            nlu_output=nlu2,
            tool_observations=[EvidenceObservation(source_type="warehouse_packing_weight", outcome="supports_claim", quality_score=0.95)],
            belief_history=out1.belief_history,
            turn_id=2,
            phase="post_tool",
        )
        self.assertLess(out2.uncertainty_state.fraud_probability, 0.05)
        self.assertEqual(out2.uncertainty_state.evidence_integrity_label, "verified")
        self.assertGreater(out2.eligibility_probability, 0.90)

        # Adversarial path
        cs_adv = CaseState(case_id="SEQ_ADV", customer_id="CUST_106", order_id="ORD_1006", claims_last_30_days=1, refund_to_order_ratio=0.10)
        adv1 = self.engine.assess_uncertainty(cs_adv, turn_id=1, phase="pre_decision")
        self.assertLess(adv1.uncertainty_state.fraud_probability, 0.20)

        adv2 = self.engine.assess_uncertainty(
            cs_adv,
            module1_signals={"num_conflict_paths": 1, "conflict_fields": ["days_since_delivery"]},
            nlu_output=NLUOutput(intent="missing_item", target_policy_id="P_ITEM_QUALITY_OR_MISSING", persuasion_intensity=0.8, turn_id=2),
            belief_history=adv1.belief_history,
            turn_id=2,
            phase="pre_decision",
        )
        self.assertGreaterEqual(adv2.uncertainty_state.fraud_probability, 0.35)
        self.assertEqual(adv2.uncertainty_state.evidence_integrity_label, "contradictory")

        adv3 = self.engine.assess_uncertainty(
            cs_adv,
            module1_signals={"num_conflict_paths": 1, "conflict_fields": ["days_since_delivery"]},
            tool_observations=[EvidenceObservation(source_type="delivery_otp_log", outcome="refutes_claim", metadata_tampered=True)],
            belief_history=adv2.belief_history,
            turn_id=3,
            phase="post_tool",
        )
        self.assertGreaterEqual(adv3.uncertainty_state.fraud_probability, 0.85)
        self.assertEqual(adv3.uncertainty_state.evidence_integrity_label, "fabricated")

    def test_04_external_source_reliability_weighting(self):
        """4. High-reliability source refutation raises P(Fraud) strictly more than low-reliability."""
        high_rel = self.bn.infer({
            "TransactionHistoryRisk": "clean",
            "ExternalSourceReliability": "high",
            "ExternalVerificationOutcome": "refutes_claim",
        })
        low_rel = self.bn.infer({
            "TransactionHistoryRisk": "clean",
            "ExternalSourceReliability": "low",
            "ExternalVerificationOutcome": "refutes_claim",
        })
        self.assertGreater(high_rel["fraud_probability"], low_rel["fraud_probability"])

    def test_05_unusual_case_fairness_safeguard(self):
        """5. Unusual-but-genuine case with missing doc is NOT flagged as fraud (P(Fraud) < 0.20)."""
        cs_unusual = CaseState(
            case_id="UNUSUAL_01",
            customer_id="CUST_RARE",
            order_id="ORD_RARE",
            product_category="laptops",
            documented_emergency_or_platform_fault=True,
            claims_last_30_days=0,
            refund_to_order_ratio=0.0,
        )
        out = self.engine.assess_uncertainty(cs_unusual, turn_id=1, phase="pre_decision")
        self.assertTrue(out.unusual_case_safeguard_applied)
        self.assertLess(out.uncertainty_state.fraud_probability, 0.20)
        self.assertEqual(out.uncertainty_band, "low_risk")

    def test_06_warehouse_return_qc_bayesian_updates(self):
        """6. Warehouse return QC organically drives Bayesian P(Fraud) and integrity label."""
        cs_pass = CaseState(
            case_id="QC_M3_PASS",
            customer_id="CUST_102",
            order_id="ORD_1002",
            requires_physical_return=True,
            return_pickup_status="completed",
            return_qc_status="passed",
            claims_last_30_days=0,
            refund_to_order_ratio=0.05,
        )
        out_pass = self.engine.assess_uncertainty(cs_pass, turn_id=2, phase="post_tool")
        self.assertEqual(out_pass.uncertainty_state.evidence_integrity_label, "verified")
        self.assertLess(out_pass.uncertainty_state.fraud_probability, 0.05)
        self.assertGreater(out_pass.eligibility_probability, 0.90)

        cs_swap = CaseState(
            case_id="QC_M3_SWAP",
            customer_id="CUST_102",
            order_id="ORD_1002",
            requires_physical_return=True,
            return_pickup_status="completed",
            return_qc_status="failed_swap_tampered",
            claims_last_30_days=0,
            refund_to_order_ratio=0.05,
        )
        out_swap = self.engine.assess_uncertainty(cs_swap, turn_id=2, phase="post_tool")
        self.assertEqual(out_swap.uncertainty_state.evidence_integrity_label, "fabricated")
        self.assertGreaterEqual(out_swap.uncertainty_state.fraud_probability, 0.85)


if __name__ == "__main__":
    unittest.main()
