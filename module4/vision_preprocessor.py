"""
Module 4 — Vision LLM (VLM) & LLM Structured Preprocessor (vision_preprocessor.py)
=================================================================================
Two-branch image/file pipeline:
  1. Generate a VLM description of the attached image (receipt vs damaged item).
  2. If DAMAGED_ITEM: compare VLM description against customer's prior description
     & order context to predict `genuineness_score` in [0.0, 1.0].
  3. If RECEIPT: pass VLM description to LLM (llama3.2:3b) to extract structured
     CSP fields (`order_id`, `proposed_refund_amount`, `purchase_date`, etc.).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from module3.schemas import EvidenceObservation


VISION_MODEL_HINTS = ("vision", "llava", "vl", "moondream", "minicpm-v", "bakllava")


class VisionPreprocessor:
    """Extracts VLM descriptions, damaged-claim genuineness, and receipt CSP fields."""

    def __init__(
        self,
        ollama_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
        llm_model: Optional[str] = None,
    ):
        self.ollama_base = (ollama_base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if vlm_model == "":
            self.vlm_model = None
        else:
            self.vlm_model = vlm_model or os.environ.get("OLLAMA_VLM_MODEL") or self._detect_vlm_model()
        self.llm_model = llm_model or os.environ.get("LLM_MODEL") or "llama3.2:3b"

    def _detect_vlm_model(self) -> Optional[str]:
        try:
            with urllib.request.urlopen(f"{self.ollama_base}/api/tags", timeout=0.6) as r:
                if r.status != 200:
                    return None
                data = json.loads(r.read().decode("utf-8"))
                for m in data.get("models", []):
                    name = m.get("name", "")
                    if any(h in name.lower() for h in VISION_MODEL_HINTS):
                        return name
        except Exception:
            pass
        return None

    def _call_ollama_chat(
        self,
        model: str,
        prompt: str,
        image_b64: Optional[str] = None,
        json_mode: bool = True,
    ) -> Optional[Dict[str, Any]]:
        msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if image_b64:
            msg["images"] = [image_b64.split(",", 1)[-1]]
        payload: Dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [msg],
        }
        if json_mode:
            payload["format"] = "json"
        try:
            req = urllib.request.Request(
                f"{self.ollama_base}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            content = out.get("message", {}).get("content", "{}")
            return json.loads(content)
        except Exception:
            return None

    def _describe_image(self, att: Dict[str, Any], fname: str) -> Dict[str, Any]:
        """Step 1: Generate VLM description and classify as damaged_item vs receipt."""
        b64 = att.get("content_base64")
        text_prev = str(att.get("text_preview") or "")
        mime = str(att.get("mime_type") or "")

        if b64 and self.vlm_model and (mime.startswith("image/") or fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))):
            prompt = (
                "Inspect this customer support image. Return ONLY JSON with keys: "
                "image_category ('damaged_item' | 'receipt' | 'other'), "
                "vlm_description (detailed 2-sentence description of all visible items, damage, or receipt text/amounts/dates), "
                "tampering_detected (boolean)."
            )
            vlm_res = self._call_ollama_chat(self.vlm_model, prompt, image_b64=b64, json_mode=True)
            if vlm_res and vlm_res.get("vlm_description"):
                vlm_res["extractor"] = f"ollama_vlm:{self.vlm_model}"
                return vlm_res

        # Deterministic/metadata fallback when no VLM is pulled or text/mock input is provided
        lower_all = f"{fname} {text_prev}".lower()
        tampered = bool(att.get("tampered")) or any(
            w in lower_all for w in ("forged", "fake", "edited", "tampered", "photoshop")
        )
        if any(w in lower_all for w in ("receipt", "invoice", "bill", "total", "paid")):
            cat = "receipt"
        elif any(w in lower_all for w in ("crack", "broken", "damage", "defect", "scratch", "dent", "dead", "photo")):
            cat = "damaged_item"
        else:
            cat = str(att.get("type") or "damaged_item")
        desc = (
            text_prev.strip()
            if text_prev.strip()
            else f"Image '{fname}' showing {cat.replace('_', ' ')}."
        )
        return {
            "image_category": cat,
            "vlm_description": desc,
            "tampering_detected": tampered,
            "extractor": "metadata_text_parser",
        }

    def _score_damaged_genuineness(
        self,
        vlm_description: str,
        customer_description: str,
        order_context: Optional[Dict[str, Any]],
        tampered: bool,
    ) -> Tuple[float, bool, str]:
        """Branch A: Compare damaged photo VLM description against prior customer description."""
        if tampered:
            return 0.05, False, "Visual tampering/forgery detected in image."

        ctx = order_context or {}
        cust_lower = customer_description.lower()
        claims_physical_breakage = bool(
            re.search(r"\b(crack|cracked|broken|shatter|shattered|dent|dented|torn|smashed|scratched)\b", cust_lower)
        )
        non_breakage_return = (
            not claims_physical_breakage
            and bool(
                re.search(
                    r"\b(did not like|didn't like|dislike|don't like|not worth|change of mind|sound quality|not as expected|not expected|wrong size|doesn't fit|not working|malfunction|return)\b",
                    cust_lower,
                )
            )
        )

        if self.vlm_model or os.environ.get("USE_OLLAMA_MATCHING") == "1":
            prompt = (
                "Compare the VLM image description against the customer's claim description and order item. "
                "Note: If the customer is requesting a return due to dislike, fit, or functional/sound-quality issues "
                "(without claiming visible physical breakage), an intact/undamaged photo of the matching product in original "
                "condition is CONSISTENT and valid evidence (genuineness_score >= 0.80, matches_description=true). "
                "Return ONLY JSON: {\"genuineness_score\": float 0.0..1.0, \"matches_description\": bool, \"rationale\": string}.\n"
                f"Customer description: {customer_description}\n"
                f"Order context: {json.dumps({k: ctx.get(k) for k in ('product_category', 'product_id', 'amount_paid') if k in ctx})}\n"
                f"VLM image description: {vlm_description}"
            )
            res = self._call_ollama_chat(self.llm_model, prompt, json_mode=True)
            if res and "genuineness_score" in res:
                score = max(0.0, min(1.0, float(res["genuineness_score"])))
                if non_breakage_return and score < 0.70 and not any(w in vlm_description.lower() for w in ("different product", "unrelated", "wrong item", "tampered", "edited")):
                    score = 0.82
                return round(score, 3), bool(res.get("matches_description", score >= 0.6)), str(res.get("rationale", ""))

        if non_breakage_return:
            return 0.82, True, "Intact product photo supports return and condition verification."

        # Deterministic semantic/keyword overlap fallback
        cust_tokens = set(re.findall(r"[a-z0-9]+", f"{customer_description} {ctx.get('product_category', '')} {ctx.get('reported_defect', '')}".lower()))
        vlm_tokens = set(re.findall(r"[a-z0-9]+", vlm_description.lower()))
        stop = {"the", "a", "an", "is", "are", "from", "my", "with", "image", "photo", "showing", "and", "in", "of", "for", "item", "damaged"}
        cust_kw = cust_tokens - stop
        vlm_kw = vlm_tokens - stop
        overlap = len(cust_kw & vlm_kw)
        union = max(len(cust_kw | vlm_kw), 1)
        jaccard = overlap / union
        if overlap >= 2:
            score = min(0.95, round(0.75 + 0.25 * jaccard, 3))
            return score, True, f"Photo description strongly aligns with customer's incident description ({overlap} matching concepts)."
        if overlap == 1:
            return 0.65, True, "Partial alignment between photo description and customer's incident description."
        return 0.30, False, "Photo description does not clearly match the customer's incident description."

    def _extract_receipt_csp_via_llm(self, vlm_description: str) -> Dict[str, Any]:
        """Branch B: Pass VLM receipt description to LLM to extract structured CSP fields."""
        prompt = (
            "Convert this receipt/invoice description into structured JSON for policy CSP evaluation. "
            "Return ONLY JSON with keys (use null if absent): "
            "order_id (string|null), proposed_refund_amount (number|null), purchase_date (YYYY-MM-DD|null), "
            "product_category (string|null), item_name (string|null).\n"
            f"Receipt description: {vlm_description}"
        )
        extracted: Dict[str, Any] = {}
        res = self._call_ollama_chat(self.llm_model, prompt, json_mode=True)
        if res and isinstance(res, dict):
            extracted.update({k: v for k, v in res.items() if v is not None})

        # Deterministic regex backfill/fallback from VLM description
        m_ord = re.search(r"\b(ORD[-_A-Z]*\d+)\b", vlm_description, re.IGNORECASE)
        if m_ord and "order_id" not in extracted:
            extracted["order_id"] = m_ord.group(1).upper().replace("-", "_")
        m_amt = re.search(r"(?:₹|rs\.?|inr)\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)", vlm_description.lower())
        if m_amt and "proposed_refund_amount" not in extracted:
            extracted["proposed_refund_amount"] = float(m_amt.group(1).replace(",", ""))
        m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", vlm_description)
        if m_date and "purchase_date" not in extracted:
            extracted["purchase_date"] = m_date.group(1)
        return extracted

    def preprocess(
        self,
        attachments: List[Dict[str, Any]],
        customer_description: str = "",
        order_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[EvidenceObservation], str, Dict[str, Any]]:
        """
        Preprocess uploaded images/files into:
          1. processed_atts (with vlm_description, genuineness_score, extracted_csp_fields)
          2. EvidenceObservation list for Module 3 BN
          3. summary string for NLU/chat
          4. merged_csp_fields extracted from receipts
        """
        processed_atts: List[Dict[str, Any]] = []
        observations: List[EvidenceObservation] = []
        summaries: List[str] = []
        merged_csp_fields: Dict[str, Any] = {}

        for idx, att in enumerate(attachments):
            fname = str(att.get("filename") or att.get("type") or f"attachment_{idx}")
            info = self._describe_image(att, fname)
            cat = info["image_category"]
            vlm_desc = info["vlm_description"]
            tampered = bool(info.get("tampering_detected", False))
            extractor = info.get("extractor", "metadata_text_parser")

            if cat == "receipt":
                csp_fields = self._extract_receipt_csp_via_llm(vlm_desc)
                merged_csp_fields.update(csp_fields)
                verified = not tampered
                genuineness_score = 0.05 if tampered else 0.92
                summaries.append(f"[receipt: {vlm_desc} | extracted_csp={csp_fields}]")
                observations.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db" if verified else "submitted_photo_video_unverified",
                        field="evidence_verification_status",
                        outcome="refutes_claim" if tampered else "supports_claim",
                        metadata_tampered=tampered,
                        quality_score=genuineness_score,
                    )
                )
                processed_atts.append({
                    "doc_id": att.get("doc_id") or f"UPL_{idx}_{fname}",
                    "type": "receipt",
                    "filename": fname,
                    "vlm_description": vlm_desc,
                    "extracted_csp_fields": csp_fields,
                    "genuineness_score": genuineness_score,
                    "verified": verified,
                    "tampered": tampered,
                    "extracted_summary": vlm_desc,
                    "extractor": f"{extractor} -> llm:{self.llm_model}",
                })
            else:
                # Damaged item photo branch: compare VLM description vs prior customer description
                gen_score, matches, rationale = self._score_damaged_genuineness(
                    vlm_desc, customer_description, order_context, tampered
                )
                verified = bool(att.get("verified", (not tampered and gen_score >= 0.60)))
                outcome = "refutes_claim" if (tampered or gen_score < 0.35) else ("supports_claim" if gen_score >= 0.60 else "inconclusive")
                summaries.append(f"[damaged_item: {vlm_desc} | genuineness={gen_score:.2f}]")
                observations.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db" if verified else "submitted_photo_video_unverified",
                        field="evidence_verification_status",
                        outcome=outcome,
                        metadata_tampered=tampered,
                        contradicts_db=(not tampered and gen_score < 0.35),
                        quality_score=gen_score,
                    )
                )
                processed_atts.append({
                    "doc_id": att.get("doc_id") or f"UPL_{idx}_{fname}",
                    "type": "photo",
                    "filename": fname,
                    "vlm_description": vlm_desc,
                    "genuineness_score": gen_score,
                    "matches_customer_description": matches,
                    "match_rationale": rationale,
                    "verified": verified,
                    "tampered": tampered,
                    "extracted_summary": f"{vlm_desc} (Genuineness: {int(gen_score * 100)}% — {rationale})",
                    "extractor": extractor,
                })

        return processed_atts, observations, " ".join(summaries), merged_csp_fields
