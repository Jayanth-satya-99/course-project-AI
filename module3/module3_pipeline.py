"""
Module 3 — Unified Probabilistic Reasoning Pipeline (Module3Engine).
Combines FraudSimilarityMatcher, EvidenceIntegrityClassifier, FraudBayesianNetwork,
Unusual-Case Fairness Safeguard, and Sequential Belief Tracker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from module1.schemas import CaseState, NLUOutput, UncertaintyState
from module3.bayesian_model import FraudBayesianNetwork
from module3.evidence_classifier import EvidenceIntegrityClassifier
from module3.fraud_similarity import FraudSimilarityMatcher
from module3.schemas import (
    BeliefStep,
    EvidenceObservation,
    Module3Output,
    SOURCE_RELIABILITY_PROFILE,
)


class Module3Engine:
    """Unified Bayesian Uncertainty & Evidence Reliability Engine."""

    def __init__(self, fraud_cases_path: Optional[str] = None, policy_path: Optional[str] = None):
        self.similarity_matcher = FraudSimilarityMatcher(
            fraud_cases_path=fraud_cases_path,
            policy_path=policy_path,
        )
        self.evidence_classifier = EvidenceIntegrityClassifier()
        self.bn = FraudBayesianNetwork()
        p_path = Path(policy_path) if policy_path else (Path(__file__).resolve().parent.parent / "policies.json")
        gt = json.loads(p_path.read_text(encoding="utf-8")).get("global_thresholds", {}) if p_path.exists() else {}
        self.fraud_block = float(gt.get("fraud_auto_block_threshold", 0.70))
        self.fraud_esc_min = float(gt.get("fraud_escalation_min_threshold", 0.35))
        self.max_claims = int(gt.get("max_claims_last_30_days", 3))
        self.max_ratio = float(gt.get("max_refund_to_order_ratio", 0.30))
        self.persuasion_threshold = float(gt.get("persuasion_manipulation_threshold", 0.60))
        self.base_fraud_prior = float(self.bn.infer({})["fraud_probability"])

    def _detect_unusual_case(self, case_state: CaseState, nlu_output: Optional[NLUOutput]) -> bool:
        """
        Detect genuinely unusual-but-legitimate requests (e.g., documented emergency,
        rare specialty category, high-value specialty electronics/laptops).
        """
        rare_categories = {"laptops", "specialty_medical", "enterprise_hardware", "networking"}
        return bool(
            case_state.documented_emergency_or_platform_fault
            or (case_state.product_category in rare_categories)
            or (case_state.policy_ambiguity_detected and (case_state.claims_last_30_days or 0) <= 1)
        )

    def _discretize_evidence(
        self,
        case_state: CaseState,
        module1_signals: Dict[str, Any],
        nlu_output: Optional[NLUOutput],
        observations: List[EvidenceObservation],
        integrity_label: str,
        sim_level: str,
        is_unusual: bool,
    ) -> Dict[str, str]:
        # 1. TransactionHistoryRisk
        claims_30 = int(case_state.claims_last_30_days or 0)
        ratio = float(case_state.refund_to_order_ratio or 0.0)
        if case_state.duplicate_claim_detected or claims_30 > self.max_claims or ratio > self.max_ratio:
            hist_risk = "high"
        elif claims_30 >= max(2, self.max_claims - 1) or ratio >= round(self.max_ratio * 0.67, 2):
            hist_risk = "moderate"
        else:
            hist_risk = "clean"

        # 2. CaseUnusualness
        unusualness = "unusual" if is_unusual else "common"

        # 3. StatementConsistency
        num_conflicts = int(module1_signals.get("num_conflict_paths", 0))
        if (
            num_conflicts > 0
            or case_state.statement_consistency_status == "contradictory"
            or any(o.contradicts_prior_turn for o in observations)
        ):
            stmt_cons = "contradictory"
        elif nlu_output and nlu_output.persuasion_intensity >= self.persuasion_threshold:
            stmt_cons = "minor_gap"
        else:
            stmt_cons = "consistent"

        # 4. DocumentAuthenticity
        qc_status = getattr(case_state, "return_qc_status", None)
        if integrity_label == "fabricated" or qc_status == "failed_swap_tampered":
            doc_auth = "tampered_fabricated"
        elif integrity_label == "verified" or qc_status == "passed":
            doc_auth = "authentic"
        elif integrity_label in {"weak", "contradictory"} or qc_status == "failed_condition":
            doc_auth = "weak_or_blurry"
        else:
            doc_auth = "missing"

        # 5. TimestampConsistency
        conflict_fields = set(module1_signals.get("conflict_fields", []))
        ts_fields = {"days_since_delivery", "hours_since_delivery", "delivery_date", "purchase_date", "incident_date"}
        if (conflict_fields & ts_fields) or any(o.timestamp_gap_hours >= 24.0 for o in observations):
            ts_cons = "contradictory"
        elif any(0.0 < o.timestamp_gap_hours < 24.0 for o in observations):
            ts_cons = "minor_drift"
        else:
            ts_cons = "matched"

        # 6. ExternalSourceReliability & ExternalVerificationOutcome
        # Normalize legacy/UI outcome aliases ("ambiguous" -> "inconclusive")
        norm_obs = []
        for o in observations:
            norm_out = "inconclusive" if o.outcome == "ambiguous" else o.outcome
            if norm_out in {"supports_claim", "inconclusive", "refutes_claim"}:
                norm_obs.append((o.source_type, norm_out))

        if qc_status == "failed_swap_tampered":
            ext_rel = "high"
            ext_out = "refutes_claim"
        elif qc_status == "failed_condition":
            ext_rel = "high"
            ext_out = "refutes_claim"
        elif qc_status == "passed":
            ext_rel = "high"
            ext_out = "supports_claim"
        elif norm_obs:
            best_source, best_out = max(
                norm_obs,
                key=lambda item: SOURCE_RELIABILITY_PROFILE.get(item[0], 0.5),
            )
            rel_val = SOURCE_RELIABILITY_PROFILE.get(best_source, 0.5)
            ext_rel = "high" if rel_val >= 0.80 else ("medium" if rel_val >= 0.60 else "low")
            ext_out = best_out
        elif (
            case_state.carrier_pod_check_status == "disputed"
            or case_state.packing_weight_or_checklist_status in {"discrepancy_confirmed", "mismatch_confirmed"}
        ):
            ext_rel = "high"
            ext_out = "supports_claim"
        elif (
            (case_state.delivery_otp_verified is True and case_state.dispute_type == "delivered_not_received")
            or (case_state.packing_weight_or_checklist_status == "matched" and case_state.issue_type == "missing_item")
        ):
            ext_rel = "high"
            ext_out = "refutes_claim"
        elif case_state.evidence_verification_status == "verified":
            ext_rel = "high"
            ext_out = "supports_claim"
        elif case_state.evidence_verification_status == "rejected":
            ext_rel = "high"
            ext_out = "refutes_claim"
        else:
            ext_rel = "medium"
            ext_out = "unchecked"

        # 7. InformationCompleteness
        req_phys = bool(getattr(case_state, "requires_physical_return", False))
        if (integrity_label == "verified" or qc_status == "passed") and case_state.order_id:
            info_comp = "complete"
        elif req_phys and qc_status in {None, "pending"}:
            info_comp = "partial_missing"
        elif integrity_label == "missing" and not (nlu_output and nlu_output.submitted_documents):
            info_comp = "partial_missing" if case_state.order_id else "severely_missing"
        else:
            info_comp = "partial_missing"

        return {
            "TransactionHistoryRisk": hist_risk,
            "CaseUnusualness": unusualness,
            "StatementConsistency": stmt_cons,
            "DocumentAuthenticity": doc_auth,
            "TimestampConsistency": ts_cons,
            "FraudCaseSimilarity": sim_level,
            "ExternalSourceReliability": ext_rel,
            "ExternalVerificationOutcome": ext_out,
            "InformationCompleteness": info_comp,
        }

    def assess_uncertainty(
        self,
        case_state: CaseState,
        module1_signals: Optional[Dict[str, Any]] = None,
        nlu_output: Optional[NLUOutput] = None,
        tool_observations: Optional[List[EvidenceObservation]] = None,
        belief_history: Optional[List[BeliefStep]] = None,
        turn_id: int = 1,
        phase: str = "pre_decision",
    ) -> Module3Output:
        signals = module1_signals or {}
        observations = tool_observations or []
        history = list(belief_history or [])

        prior_fraud = (
            history[-1].posterior_fraud_prob
            if history
            else float(case_state.fraud_probability if case_state.fraud_probability is not None else self.base_fraud_prior)
        )

        # 1. 5-Way Evidence Integrity Classification
        integrity_label, rel_score, source_scores = self.evidence_classifier.classify(
            case_state, signals, nlu_output, observations
        )

        # 2. Known-Fraud Similarity Matching
        sim_score, matched_ids, sim_level = self.similarity_matcher.match(
            case_state, signals, nlu_output, observations
        )

        # 3. Unusual-Case Fairness Safeguard
        is_unusual = self._detect_unusual_case(case_state, nlu_output)

        # 4. Discrete Bayesian Network Exact Inference
        bn_evidence = self._discretize_evidence(
            case_state, signals, nlu_output, observations, integrity_label, sim_level, is_unusual
        )
        infer_res = self.bn.infer(bn_evidence)
        fraud_prob = float(infer_res["fraud_probability"])
        elig_prob = float(infer_res["eligibility_probability"])
        top_drivers = list(infer_res["top_drivers"])

        # Uncertainty band aligned with policies.json thresholds
        if fraud_prob >= self.fraud_block:
            band = "high_risk_block"
        elif fraud_prob >= self.fraud_esc_min:
            band = "uncertain_escalate"
        else:
            band = "low_risk"

        safeguard_applied = bool(is_unusual and fraud_prob < 0.25)

        step = BeliefStep(
            turn_id=turn_id,
            phase=phase,
            prior_fraud_prob=round(prior_fraud, 4),
            posterior_fraud_prob=fraud_prob,
            eligibility_prob=elig_prob,
            evidence_integrity_label=integrity_label,
            evidence_reliability_score=rel_score,
            active_bn_evidence=bn_evidence,
            top_drivers=top_drivers,
            unusual_case_safeguard_applied=safeguard_applied,
        )
        history.append(step)

        unc_state = UncertaintyState(
            fraud_probability=fraud_prob,
            evidence_integrity_label=integrity_label,
            source_reliability_scores=source_scores,
        )

        return Module3Output(
            uncertainty_state=unc_state,
            eligibility_probability=elig_prob,
            evidence_reliability_score=rel_score,
            fraud_similarity_score=sim_score,
            matched_fraud_case_ids=matched_ids,
            unusual_case_detected=is_unusual,
            unusual_case_safeguard_applied=safeguard_applied,
            uncertainty_band=band,
            belief_history=history,
            factor_breakdown=bn_evidence,
        )

    # ------------------------------------------------------------------
    # Downstream Adapters
    # ------------------------------------------------------------------
    @staticmethod
    def to_module1_uncertainty_state(output: Module3Output) -> UncertaintyState:
        return output.uncertainty_state

    @staticmethod
    def to_rl_uncertainty_features(output: Module3Output) -> Dict[str, Any]:
        lbl = output.uncertainty_state.evidence_integrity_label
        return {
            "fraud_probability": output.uncertainty_state.fraud_probability,
            "eligibility_probability": output.eligibility_probability,
            "evidence_reliability_score": output.evidence_reliability_score,
            "unusual_case_flag": int(output.unusual_case_safeguard_applied),
            "integrity_one_hot": {
                "missing": int(lbl == "missing"),
                "weak": int(lbl == "weak"),
                "contradictory": int(lbl == "contradictory"),
                "fabricated": int(lbl == "fabricated"),
                "verified": int(lbl == "verified"),
            },
        }

    @staticmethod
    def to_fraud_analysis_context(output: Module3Output) -> Dict[str, Any]:
        latest = output.belief_history[-1] if output.belief_history else None
        return {
            "fraud_probability": output.uncertainty_state.fraud_probability,
            "eligibility_probability": output.eligibility_probability,
            "uncertainty_band": output.uncertainty_band,
            "evidence_integrity_label": output.uncertainty_state.evidence_integrity_label,
            "evidence_reliability_score": output.evidence_reliability_score,
            "matched_fraud_case_ids": list(output.matched_fraud_case_ids),
            "unusual_case_safeguard_applied": output.unusual_case_safeguard_applied,
            "top_drivers": list(latest.top_drivers) if latest else [],
            "posterior_shift": (
                round(latest.posterior_fraud_prob - latest.prior_fraud_prob, 4)
                if latest else 0.0
            ),
        }
