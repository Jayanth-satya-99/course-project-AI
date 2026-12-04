"""
Module 3 — Known-Fraud Similarity Matcher (FraudSimilarityMatcher).
Matches current behavioral & evidence signals against historical confirmed-fraud
signatures in data/fraud_cases.json using weighted cosine similarity.
Fairness rule: never includes benign rarity features in the similarity vector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from module1.schemas import CaseState, NLUOutput
from module3.schemas import EvidenceObservation


FEATURE_WEIGHTS: Dict[str, float] = {
    "high_repeat_claims": 1.4,
    "otp_contradiction": 1.6,
    "weight_contradiction": 1.5,
    "doc_tampered": 2.0,
    "story_shift": 1.5,
    "prior_approval_claim": 1.2,
    "high_persuasion": 0.9,
}


class FraudSimilarityMatcher:
    """Computes weighted cosine similarity against historical fraud cases."""

    def __init__(self, fraud_cases_path: Optional[str] = None, policy_path: Optional[str] = None):
        root = Path(__file__).resolve().parent.parent
        self.path = Path(fraud_cases_path) if fraud_cases_path else (root / "data" / "fraud_cases.json")
        self.fraud_cases: List[Dict[str, Any]] = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists()
            else []
        )
        p_path = Path(policy_path) if policy_path else (root / "policies.json")
        gt = json.loads(p_path.read_text(encoding="utf-8")).get("global_thresholds", {}) if p_path.exists() else {}
        self.max_claims_norm = float(gt.get("max_claims_last_30_days", 3)) + 1.0
        self.max_ratio_norm = float(gt.get("max_refund_to_order_ratio", 0.30)) + 0.10

    def extract_vector(
        self,
        case_state: CaseState,
        module1_signals: Optional[Dict[str, Any]] = None,
        nlu_output: Optional[NLUOutput] = None,
        observations: Optional[List[EvidenceObservation]] = None,
    ) -> Dict[str, float]:
        signals = module1_signals or {}
        obs_list = observations or []

        claims_30 = float(case_state.claims_last_30_days or 0)
        ratio = float(case_state.refund_to_order_ratio or 0.0)
        dup = 1.0 if case_state.duplicate_claim_detected else 0.0
        high_repeat = min(1.0, max(dup, claims_30 / self.max_claims_norm, ratio / self.max_ratio_norm))

        conflict_fields = set(signals.get("conflict_fields", []))
        otp_contra = 1.0 if (
            case_state.delivery_otp_verified is True
            and case_state.dispute_type == "delivered_not_received"
        ) else 0.0
        weight_contra = 1.0 if (
            case_state.packing_weight_or_checklist_status == "matched"
            and case_state.issue_type == "missing_item"
        ) else 0.0

        doc_tampered = 1.0 if (
            case_state.evidence_integrity_label == "fabricated"
            or getattr(case_state, "return_qc_status", None) == "failed_swap_tampered"
            or any(o.metadata_tampered or o.duplicate_hash_match for o in obs_list)
        ) else 0.0

        story_shift = 1.0 if (
            signals.get("num_conflict_paths", 0) > 0
            or case_state.statement_consistency_status == "contradictory"
            or bool(conflict_fields)
            or any(o.contradicts_db or o.contradicts_prior_turn for o in obs_list)
        ) else 0.0

        prior_app = 1.0 if (
            case_state.customer_claims_prior_approval is True
            and case_state.prior_approval_ticket_verified is not True
        ) else 0.0

        persuasion = float(nlu_output.persuasion_intensity) if nlu_output else 0.0

        return {
            "high_repeat_claims": high_repeat,
            "otp_contradiction": otp_contra,
            "weight_contradiction": weight_contra,
            "doc_tampered": doc_tampered,
            "story_shift": story_shift,
            "prior_approval_claim": prior_app,
            "high_persuasion": persuasion,
        }

    def match(
        self,
        case_state: CaseState,
        module1_signals: Optional[Dict[str, Any]] = None,
        nlu_output: Optional[NLUOutput] = None,
        observations: Optional[List[EvidenceObservation]] = None,
    ) -> Tuple[float, List[str], str]:
        """Return (max_similarity_score, matched_case_ids, discrete_level)."""
        vec = self.extract_vector(case_state, module1_signals, nlu_output, observations)
        core_risk_sum = sum(v for k, v in vec.items() if k != "high_persuasion")
        # Persuasion alone (with zero factual/behavioral fraud signals) must not match fraud cases
        if core_risk_sum < 0.25:
            return 0.0, [], "low"

        best_sim = 0.0
        matched: List[str] = []

        for fc in self.fraud_cases:
            f_vec = fc.get("features", {})
            dot = 0.0
            norm_a = 0.0
            norm_b = 0.0
            for k, w in FEATURE_WEIGHTS.items():
                a = vec.get(k, 0.0) * w
                b = float(f_vec.get(k, 0.0)) * w
                dot += a * b
                norm_a += a * a
                norm_b += b * b
            raw_cos = dot / (math.sqrt(norm_a) * math.sqrt(norm_b)) if (norm_a > 0 and norm_b > 0) else 0.0
            mag_factor = min(1.0, math.sqrt(norm_a) / 1.5)
            sim = raw_cos * mag_factor
            if sim >= 0.55:
                matched.append(fc["case_id"])
            if sim > best_sim:
                best_sim = sim

        best_sim = round(min(1.0, best_sim), 3)
        if best_sim >= 0.72:
            level = "high"
        elif best_sim >= 0.42:
            level = "medium"
        else:
            level = "low"
        return best_sim, matched, level
