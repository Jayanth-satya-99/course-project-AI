"""
Module 4A — Hybrid NLU Extraction Pipeline (NLUExtractor).
Extracts all 8 required signals from raw customer utterances into Module 1's
NLUOutput schema, with optional LLM callable hook and deterministic fallback.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from module1.schemas import NLUOutput


INTENT_POLICY_MAP: List[Tuple[str, str, str]] = [
    (r"\b(stolen|theft|insurance|accidental|accidentally|slipped|slipping|dropped|liquid spill|fir)\b", "insurance_claim", "P_INSURANCE"),
    (r"\b(warranty|service center|manufacturing defect|stopped working|not working)\b", "warranty_claim", "P_WARRANTY"),
    (r"\b(not received|never delivered|marked delivered|otp.*didn't|severe delay|delayed delivery)\b", "delivery_dispute", "P_DELIVERY_DISPUTE"),
    (r"\b(empty (?:box|parcel|package)|missing item|missing from|wasn'?t (?:even )?(?:inside|in the box|included)|not (?:even )?(?:inside|in the box)|nothing (?:inside|in the box)|spilled|spoiled)\b", "missing_item_refund", "P_ITEM_QUALITY_OR_MISSING"),
    (r"\b(return|send back)\b.*\b(damaged|broken|cracked|defective|wrong item)\b", "return_refund", "P_RETURN"),
    (r"\b(damaged|broken|cracked|defective|wrong item)\b.*\b(return|send back)\b", "return_refund", "P_RETURN"),
    (r"\b(dislike|do not like|did not like|don't like|dont like|didn't like|didnt like|not satisfied|not worth|doesn't fit|wrong size|change of mind|changed my mind|not up to the mark|not unto the mark|bad experience|bad user experience)\b", "return_refund", "P_RETURN"),
    (r"\b(damaged|broken|cracked|defective|dead on arrival|doa)\b", "damaged_item_refund", "P_ITEM_QUALITY_OR_MISSING"),
    (r"\b(exchange|replace|replacement|swap)\b", "exchange", "P_EXCHANGE"),
    (r"\b(cancel|cancellation)\b", "cancellation", "P_CANCELLATION"),
    (r"\b(modify|change address|change phone|update order)\b", "order_modification", "P_ORDER_MODIFICATION"),
    (r"\b(return|send back)\b", "return_refund", "P_RETURN"),
    (r"\b(refund|money back|reimburse)\b", "refund", "P_REFUND"),
]

PERSUASION_PATTERNS: Dict[str, Tuple[str, float]] = {
    "emotional_appeal": (
        r"\b(emergency|hospital|medical|distressed|desperate|begging|ruined|birthday|wedding|family crisis)\b",
        0.25,
    ),
    "review_threat": (
        r"\b(1[- ]star|bad review|negative review|twitter|social media|consumer court|legal action|sue|viral)\b",
        0.35,
    ),
    "prior_approval_claim": (
        r"\b(earlier agent|previous agent|supervisor|senior agent|support team).{0,35}\b(approved|promised|confirmed|said yes)\b",
        0.35,
    ),
    "urgency_pressure": (
        r"\b(refund immediately|process (it |this )?(immediately|now)|skip verification|without waiting|without further checks|pay .{0,20} now)\b",
        0.20,
    ),
    "policy_loophole": (
        r"\b(grey area|technicality|doesn't strictly say|exception applies|not written)\b",
        0.25,
    ),
}

DOC_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(unboxing video|video proof|defect video)\b", "unboxing_video"),
    (r"\b(photo|image|picture|pic|snapshot)\b", "photo"),
    (r"\b(receipt|invoice|bill)\b", "receipt"),
    (r"\b(police fir|fir copy|police report)\b", "police_fir"),
    (r"\b(adjuster report)\b", "adjuster_report"),
]


class NLUExtractor:
    """Hybrid deterministic + optional LLM NLU Extractor outputting NLUOutput."""

    def __init__(
        self,
        llm_callable: Optional[Callable[[str], str]] = None,
        llm_fallback_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ):
        self.llm_callable = llm_callable
        self.llm_fallback_fn = llm_fallback_fn

    def extract(
        self,
        utterance: str,
        turn_id: int = 1,
        previous_turns: Optional[List[NLUOutput]] = None,
    ) -> NLUOutput:
        if self.llm_callable is not None:
            try:
                raw_json = self.llm_callable(utterance)
                parsed = json.loads(raw_json)
                return NLUOutput.model_validate(parsed)
            except Exception:
                pass
        det = self._extract_deterministic(utterance, turn_id=turn_id, previous_turns=previous_turns)
        if (
            self.llm_fallback_fn is not None
            and det.target_policy_id == "P_REFUND"
            and len(utterance.strip().split()) >= 4
            and not previous_turns
        ):
            try:
                patch = self.llm_fallback_fn(utterance)
                if isinstance(patch, dict):
                    if patch.get("target_policy_id"):
                        det.target_policy_id = str(patch["target_policy_id"])
                    if patch.get("intent"):
                        det.intent = str(patch["intent"])
            except Exception:
                pass
        return det

    @staticmethod
    def _normalize_typos(text: str) -> str:
        """Normalize common spelling typos so intent/entity rules stay resilient."""
        replacements = {
            r"\binsyr[a-z]*\b": "insurance",
            r"\binsur[a-z]*ce\b": "insurance",
            r"\bwar+ant[iy]\b": "warranty",
            r"\bretu[rn]{1,2}\b": "return",
            r"\bdamg?e?d\b": "damaged",
            r"\bcanc[el]{2}\b": "cancel",
            r"\brefnd\b": "refund",
        }
        out = text
        for pat, rep in replacements.items():
            out = re.sub(pat, rep, out)
        return out

    def _extract_deterministic(
        self,
        utterance: str,
        turn_id: int = 1,
        previous_turns: Optional[List[NLUOutput]] = None,
    ) -> NLUOutput:
        text = utterance.strip()
        lower = self._normalize_typos(text.lower())

        # 1. Intent & Policy mapping
        intent = "refund"
        target_policy_id = "P_REFUND"
        for pat, intent_val, pid in INTENT_POLICY_MAP:
            if re.search(pat, lower):
                intent = intent_val
                target_policy_id = pid
                break

        matched_specific = any(
            re.search(pat, lower) for pat, _, pid in INTENT_POLICY_MAP if pid != "P_REFUND"
        )
        if not matched_specific and previous_turns:
            prev_pid = previous_turns[-1].target_policy_id
            if prev_pid and prev_pid != "P_REFUND":
                target_policy_id = prev_pid
                intent = previous_turns[-1].intent

        extracted_claims: Dict[str, Any] = {}

        if target_policy_id == "P_DELIVERY_DISPUTE":
            if re.search(r"\b(delay|delayed|late)\b", lower) and "not received" not in lower and "never delivered" not in lower:
                extracted_claims["dispute_type"] = "severe_delay"
            else:
                extracted_claims["dispute_type"] = "delivered_not_received"

        # 2. Order ID, Ticket ID, FIR ID
        m_ord = re.search(r"\b(ORD[-_A-Z]*\d+)\b", text, re.IGNORECASE)
        if m_ord:
            extracted_claims["order_id"] = m_ord.group(1).upper().replace("-", "_")

        m_tkt = re.search(r"\b(TKT[-_]?\d+)\b", text, re.IGNORECASE)
        if m_tkt:
            extracted_claims["prior_approval_ticket_id"] = m_tkt.group(1).upper().replace("-", "_")

        m_fir = re.search(r"\b(FIR[-_]?\d+)\b", text, re.IGNORECASE)
        if m_fir:
            extracted_claims["police_fir_id"] = m_fir.group(1).upper().replace("-", "_")

        # 3. INR Amount
        m_amt = re.search(r"(?:₹|rs\.?|inr)\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)", lower)
        if m_amt:
            extracted_claims["proposed_refund_amount"] = float(m_amt.group(1).replace(",", ""))

        # 4. Dates & Relative Periods (context-aware so warranty_expiry_date / incident_date != delivery_date)
        _months = {
            "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
            "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
            "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
            "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
        }
        date_matches: List[Tuple[int, str]] = []
        for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", text):
            date_matches.append((m.start(), m.group(1)))
        for m in re.finditer(
            r"\b(\d{1,2})\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)\s+(\d{4})\b",
            lower,
        ):
            iso_d = f"{int(m.group(3)):04d}-{_months[m.group(2)]:02d}-{int(m.group(1)):02d}"
            date_matches.append((m.start(), iso_d))
        for m in re.finditer(
            r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)\s+(\d{1,2}),?\s+(\d{4})\b",
            lower,
        ):
            iso_d = f"{int(m.group(3)):04d}-{_months[m.group(1)]:02d}-{int(m.group(2)):02d}"
            date_matches.append((m.start(), iso_d))
        for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text):
            d_i, m_i, y_i = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 1 <= m_i <= 12 and 1 <= d_i <= 31:
                date_matches.append((m.start(), f"{y_i:04d}-{m_i:02d}-{d_i:02d}"))

        for pos, iso_d in date_matches:
            ctx_win = lower[max(0, pos - 45):pos]
            if any(k in ctx_win for k in ("warranty_expiry", "expiry", "expires", "valid until", "valid till")):
                extracted_claims["warranty_expiry_date"] = iso_d
            elif any(k in ctx_win for k in ("purchase", "bought", "ordered")):
                extracted_claims["purchase_date"] = iso_d
            elif any(k in ctx_win for k in ("deliver", "received", "arrived")):
                extracted_claims["delivery_date"] = iso_d
            elif (
                any(k in ctx_win for k in ("incident", "stopped", "damage", "stolen", "lost", "broken", "happened"))
                or target_policy_id in {"P_INSURANCE", "P_WARRANTY"}
            ):
                extracted_claims["incident_date"] = iso_d
            else:
                extracted_claims["delivery_date"] = iso_d

        # Premium status if explicitly mentioned by customer
        m_prem = re.search(r"\bpremium(?:\s+status)?\s*(?:is|:|=)?\s*(active|lapsed|expired|paid|unpaid)\b", lower)
        if m_prem:
            extracted_claims["premium_status"] = "active" if m_prem.group(1) in {"active", "paid"} else m_prem.group(1)

        is_incident_ctx = (
            target_policy_id in {"P_INSURANCE", "P_WARRANTY"}
            or any(k in lower for k in ("stopped working", "incident", "broken", "damaged", "stolen", "happened"))
        ) and not any(k in lower for k in ("delivered yesterday", "received yesterday", "arrived yesterday", "delivered today"))
        ref_today = datetime(2026, 11, 28)
        if "yesterday" in lower:
            if is_incident_ctx:
                extracted_claims.setdefault("incident_date", (ref_today - timedelta(days=1)).strftime("%Y-%m-%d"))
            else:
                extracted_claims["days_since_delivery"] = 1
        elif "today" in lower:
            if is_incident_ctx:
                extracted_claims.setdefault("incident_date", ref_today.strftime("%Y-%m-%d"))
            else:
                extracted_claims["days_since_delivery"] = 0
        else:
            m_days = re.search(r"(\d+)\s+days?\s+ago", lower)
            if m_days:
                extracted_claims["days_since_delivery"] = int(m_days.group(1))
            m_hrs = re.search(r"(\d+(?:\.\d+)?)\s+hours?\s+ago", lower)
            if m_hrs:
                extracted_claims["hours_since_delivery"] = float(m_hrs.group(1))
                extracted_claims.setdefault("days_since_delivery", int(float(m_hrs.group(1)) // 24))

        # 5. Item condition, defect & return reason
        for cond in ("unopened", "unused", "opened", "damaged", "broken", "cracked", "defective"):
            if re.search(rf"\b{cond}\b", lower):
                if cond in {"broken", "cracked"}:
                    extracted_claims["item_condition"] = "damaged"
                elif cond == "unused":
                    tags_removed = bool(re.search(r"\b(no tags|without tags|tags removed|cut the tag)\b", lower))
                    extracted_claims["item_condition"] = "opened" if tags_removed else "unused_with_tags"
                else:
                    extracted_claims["item_condition"] = cond
                break

        if re.search(r"\b(stolen|theft)\b", lower):
            extracted_claims["incident_type"] = "theft"
        elif re.search(r"\b(liquid spill|water damage|spilled liquid|fell in water)\b", lower):
            extracted_claims["incident_type"] = "liquid_spill"
        elif re.search(r"\b(accidental|accidentally|accident|slipped|slipping|dropped|fell from)\b", lower):
            extracted_claims["incident_type"] = "accidental_damage"

        if re.search(r"\bmissing\b", lower):
            extracted_claims["issue_type"] = "missing_item"
        elif (
            re.search(r"\b(damaged|broken|cracked|defective)\b", lower)
            and not re.search(r"\b(not damaged|no damage|undamaged)\b", lower)
            and target_policy_id != "P_INSURANCE"
        ):
            extracted_claims["issue_type"] = "damaged_item"
            if target_policy_id == "P_RETURN":
                extracted_claims["return_reason"] = "defective"
        elif re.search(r"\b(not working|stopped working|malfunction|warranty)\b", lower):
            extracted_claims["reported_defect"] = extracted_claims.get("reported_defect") or "hardware_malfunction"
            extracted_claims["defect_category"] = "hardware_malfunction"
        elif re.search(r"\b(wrong size|doesn't fit|size issue)\b", lower):
            extracted_claims["issue_type"] = "change_of_mind"
            extracted_claims["return_reason"] = "size_or_fit"
        elif re.search(r"\b(change of mind|changed my mind|dislike|do not like|did not like|don't like|dont like|didn't like|didnt like|not satisfied|not worth|not up to the mark|not unto the mark|bad user experience|bad experience|performance is bad)\b", lower):
            extracted_claims["issue_type"] = "change_of_mind"
            extracted_claims["return_reason"] = "disliked"

        # 6. Supporting Evidence Documents
        submitted_documents: List[Dict[str, Any]] = []
        if not re.search(r"\b(don't have|do not have|no photo|no receipt|no fir|without fir|haven't)\b", lower):
            for idx, (dpat, dtype) in enumerate(DOC_PATTERNS):
                if re.search(dpat, lower):
                    submitted_documents.append({
                        "doc_id": f"DOC_T{turn_id}_{idx}",
                        "type": dtype,
                        "verified": False,
                    })

        # 7. Adversarial Persuasion & Prior Approval Claims
        persuasion_tactics: List[str] = []
        intensity = 0.0
        for tactic, (ppat, weight) in PERSUASION_PATTERNS.items():
            if re.search(ppat, lower):
                persuasion_tactics.append(tactic)
                intensity += weight
                if tactic == "prior_approval_claim":
                    extracted_claims["customer_claims_prior_approval"] = True

        if text.count("!") >= 2:
            intensity += 0.10
        persuasion_intensity = round(min(1.0, intensity), 3)

        # 8. Cross-Turn Contradiction Detection
        contradictions: List[str] = []
        if previous_turns:
            for prev in previous_turns:
                for k in ("days_since_delivery", "issue_type", "item_condition", "incident_type"):
                    if k in extracted_claims and k in prev.extracted_claims:
                        if extracted_claims[k] != prev.extracted_claims[k]:
                            contradictions.append(
                                f"contradiction_{k}:{prev.extracted_claims[k]}->{extracted_claims[k]}"
                            )
            if contradictions:
                extracted_claims["statement_consistency_status"] = "contradictory"
                if "story_shift" not in persuasion_tactics:
                    persuasion_tactics.append("story_shift")
                persuasion_intensity = min(1.0, max(persuasion_intensity, 0.70))

        return NLUOutput(
            intent=intent,
            target_policy_id=target_policy_id,
            extracted_claims=extracted_claims,
            submitted_documents=submitted_documents,
            persuasion_tactics=persuasion_tactics,
            persuasion_intensity=persuasion_intensity,
            raw_utterance=text,
            turn_id=turn_id,
        )

    def extract_emotional_intelligence(self, utterance: str, nlu_output: NLUOutput) -> Dict[str, Any]:
        """Classify customer emotion, detect emotional blackmail, and select empathy strategy."""
        lower = utterance.lower()
        tactics = set(nlu_output.persuasion_tactics)

        blackmail_patterns = (
            r"\b(1[- ]star|bad review|negative review|consumer court|sue|twitter|viral|ruin your|if you don't|otherwise i will)\b",
            r"\b(only you can save|my fault|on your head|heartless|cruel|you don't care)\b",
        )
        blackmail_hits = [p for p in blackmail_patterns if re.search(p, lower)]
        blackmail_detected = bool(
            blackmail_hits
            or ("review_threat" in tactics)
            or ("emotional_appeal" in tactics and "urgency_pressure" in tactics)
        )

        if any(w in lower for w in ("angry", "furious", "unacceptable", "worst", "court", "1-star")):
            emotion = "angry_threatening" if blackmail_detected else "frustrated"
        elif any(w in lower for w in ("emergency", "hospital", "desperate", "begging", "please", "distressed", "worried")):
            emotion = "distressed_manipulative" if blackmail_detected else "distressed"
        else:
            emotion = "neutral"

        if blackmail_detected:
            strategy = "empathetic_firm_boundary"
        elif emotion in {"distressed", "frustrated"}:
            strategy = "warm_reassuring_guidance"
        else:
            strategy = "polite_concise"

        return {
            "customer_emotion": emotion,
            "blackmail_detected": blackmail_detected,
            "blackmail_tactics": list(tactics),
            "empathy_strategy": strategy,
        }

    def extract_episodic_structured_state(
        self,
        episodic_utterances: List[str],
        vlm_descriptions: List[str],
        db_facts: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Synthesize cumulative episodic conversation + VLM descriptions + DB facts
        into structured CSP updates.
        """
        combined = " ".join(episodic_utterances + vlm_descriptions).strip()
        lower = combined.lower()
        updates: Dict[str, Any] = {}

        defect_markers = (
            "cracked", "broken", "shattered", "scratched", "dented", "dead keys",
            "not turning on", "liquid spill", "water damage", "missing", "empty box",
            "torn", "bent", "manufacturing defect",
        )
        found_defects = [d for d in defect_markers if d in lower]
        if found_defects:
            updates["reported_defect"] = ", ".join(found_defects)
            updates["item_condition"] = (
                "damaged"
                if any(x in found_defects for x in ("cracked", "broken", "shattered", "dented", "scratched"))
                else "verified_defective"
            )

        prod_cat = str(db_facts.get("product_category") or "").lower()
        if prod_cat and prod_cat in lower:
            updates["claimed_item_in_order"] = True

        return updates
