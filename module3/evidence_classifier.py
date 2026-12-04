"""
Module 3 — 5-Way Evidence Integrity Classifier (EvidenceIntegrityClassifier).
Explicitly separates: fabricated, contradictory, verified, weak, missing,
and computes a source-reliability-weighted evidence_reliability_score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from module1.schemas import CaseState, NLUOutput
from module3.schemas import EvidenceObservation, SOURCE_RELIABILITY_PROFILE


class EvidenceIntegrityClassifier:
    """Classifies case evidence into one of 5 explicit integrity labels."""

    def classify(
        self,
        case_state: CaseState,
        module1_signals: Optional[Dict[str, Any]] = None,
        nlu_output: Optional[NLUOutput] = None,
        observations: Optional[List[EvidenceObservation]] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Return (evidence_integrity_label, evidence_reliability_score, source_reliability_scores).
        Priority order:
          1. fabricated
          2. contradictory
          3. verified
          4. weak
          5. missing
        """
        signals = module1_signals or {}
        obs_list = observations or []

        source_scores: Dict[str, float] = {}
        for o in obs_list:
            rel = SOURCE_RELIABILITY_PROFILE.get(o.source_type, 0.50)
            source_scores[o.source_type] = rel

        qc_status = getattr(case_state, "return_qc_status", None)
        if qc_status in {"passed", "failed_condition", "failed_swap_tampered"}:
            source_scores["warehouse_return_qc"] = SOURCE_RELIABILITY_PROFILE["warehouse_return_qc"]

        # Include submitted docs from NLU
        has_docs = bool(nlu_output and nlu_output.submitted_documents) or (
            case_state.evidence_verification_status in {"pending", "verified", "rejected"}
        )
        if nlu_output:
            for d in nlu_output.submitted_documents:
                stype = "internal_order_payment_db" if d.get("verified") else "submitted_photo_video_unverified"
                source_scores.setdefault(
                    d.get("type", stype),
                    0.90 if d.get("verified") else 0.45,
                )

        # 1. FABRICATED (including return-swap / counterfeit item caught at warehouse QC)
        tampered = any(o.metadata_tampered or o.duplicate_hash_match for o in obs_list)
        if (
            case_state.evidence_integrity_label == "fabricated"
            or qc_status == "failed_swap_tampered"
            or tampered
        ):
            return "fabricated", 0.05, source_scores

        # 2. CONTRADICTORY (including item condition refuted at warehouse QC)
        has_conflicts = (
            signals.get("num_conflict_paths", 0) > 0
            or case_state.statement_consistency_status == "contradictory"
            or qc_status == "failed_condition"
            or any(o.contradicts_db or o.contradicts_prior_turn for o in obs_list)
            or any(
                o.outcome == "refutes_claim"
                and SOURCE_RELIABILITY_PROFILE.get(o.source_type, 0.5) >= 0.70
                for o in obs_list
            )
        )
        if case_state.evidence_integrity_label == "contradictory" or has_conflicts:
            return "contradictory", 0.22, source_scores

        # 3. VERIFIED (authoritative doc verification OR passed warehouse return QC)
        all_docs_verified = (
            nlu_output is not None
            and len(nlu_output.submitted_documents) > 0
            and all(d.get("verified") is True for d in nlu_output.submitted_documents)
        )
        if (
            qc_status == "passed"
            or case_state.evidence_verification_status == "verified"
            or (case_state.evidence_integrity_label == "verified" and all_docs_verified)
        ):
            rel = max([0.85] + list(source_scores.values()))
            return "verified", round(min(1.0, rel), 3), source_scores

        # 4. WEAK
        low_quality = any(o.quality_score < 0.60 for o in obs_list)
        low_rel_only = bool(source_scores) and max(source_scores.values()) < 0.60
        if (
            case_state.evidence_integrity_label == "weak"
            or (has_docs and (low_quality or low_rel_only or case_state.evidence_verification_status == "pending"))
        ):
            rel = sum(source_scores.values()) / len(source_scores) if source_scores else 0.42
            return "weak", round(min(0.60, max(0.25, rel)), 3), source_scores

        # 5. MISSING
        return "missing", 0.30, source_scores
