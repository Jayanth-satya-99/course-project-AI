"""
Module 4 — Domain-Calibrated Vision LLM (VLM) & LLM Structured Preprocessor
===========================================================================
Two-branch image/file pipeline with specialized model preference (`claims-vlm`)
and calibrated attribute scoring (`models/vlm_calibration.json`):
  1. Detect specialized domain VLM (`claims-vlm`) first in Ollama, falling back
     to generic VLMs (`qwen2.5vl:7b`, `llava`, etc.) with domain calibration prompt.
  2. Context-aware visual extraction passing `order_context` & `customer_description`
     to distinguish:
       - verified genuine damage / intact return / readable matching receipt
       - weak blurry/glare phone photo (ask clearer photo, NEVER false fraud)
       - mismatched wrong product or wrong-order receipt (contradictory)
       - digitally spliced/stock tampering (fabricated)
  3. Score extracted visual attributes through trained `models/vlm_calibration.json`.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from module3.schemas import EvidenceObservation
from module4.hf_vlm_backend import LocalHFVisionEngine
from shared.env_loader import load_env


SPECIALIZED_VLM_HINTS = ("claims-vlm", "claims_vlm", "ecommerce-vlm", "refund-vlm")
VISION_MODEL_HINTS = ("vision", "llava", "vl", "moondream", "minicpm-v", "bakllava")
DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "models" / "vlm_calibration.json"


class VisionPreprocessor:
    """Extracts context-aware VLM descriptions, calibrated genuineness, and receipt CSP fields."""

    def __init__(
        self,
        ollama_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        calibration_path: Optional[str] = None,
        hf_backend: Optional[LocalHFVisionEngine] = None,
    ):
        load_env()
        self.ollama_base = (ollama_base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if vlm_model == "":
            self.vlm_model = None
        else:
            self.vlm_model = vlm_model or os.environ.get("OLLAMA_VLM_MODEL") or self._detect_vlm_model()
        self.llm_model = llm_model or os.environ.get("LLM_MODEL") or "llama3.2:3b"
        self.calibrator = self._load_calibrator(calibration_path)
        self.hf_backend = hf_backend or LocalHFVisionEngine()
        self.is_specialized_vlm = bool(
            (self.vlm_model and any(h in self.vlm_model.lower() for h in SPECIALIZED_VLM_HINTS))
            or (self.hf_backend.is_ready and bool(self.hf_backend.vlm_model_id or self.hf_backend.integrity_model_id))
        )

    @staticmethod
    def _load_calibrator(calibration_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        path = Path(calibration_path) if calibration_path else DEFAULT_CALIBRATION_PATH
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _detect_vlm_model(self) -> Optional[str]:
        try:
            with urllib.request.urlopen(f"{self.ollama_base}/api/tags", timeout=0.6) as r:
                if r.status != 200:
                    return None
                data = json.loads(r.read().decode("utf-8"))
                names = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                # 1. Prefer specialized domain-adapted / fine-tuned claims VLM first
                for name in names:
                    if any(h in name.lower() for h in SPECIALIZED_VLM_HINTS):
                        return name
                # 2. Fallback to generic VLM
                for name in names:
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
            "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "30m"),
            "options": {"temperature": 0.1, "top_p": 0.85},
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

    def preload_models(self, warm_ollama: bool = True) -> Dict[str, Any]:
        """Eagerly load all HF & Ollama models once into memory and keep them warm for reuse."""
        hf_res = self.hf_backend.preload_all_models()
        ollama_warmed: List[str] = []
        if warm_ollama:
            keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")
            models_to_warm = [self.llm_model]
            if self.vlm_model and not (self.hf_backend.is_ready and self.hf_backend.vlm_model_id):
                models_to_warm.append(self.vlm_model)
            for mod in dict.fromkeys(m for m in models_to_warm if m):
                try:
                    req = urllib.request.Request(
                        f"{self.ollama_base}/api/generate",
                        data=json.dumps({"model": mod, "keep_alive": keep_alive, "stream": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as r:
                        if r.status == 200:
                            ollama_warmed.append(mod)
                except Exception:
                    pass
        return {"hf": hf_res, "ollama_warmed": ollama_warmed}

    def _describe_image(
        self,
        att: Dict[str, Any],
        fname: str,
        customer_description: str = "",
        order_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Step 1: Context-aware VLM inspection returning calibrated visual attributes."""
        b64 = att.get("content_base64")
        text_prev = str(att.get("text_preview") or "")
        mime = str(att.get("mime_type") or "")
        ctx = order_context or {}
        safe_ctx = {
            k: ctx.get(k)
            for k in ("product_category", "ordered_product_id", "product_id", "amount_paid")
            if ctx.get(k) is not None
        }

        if b64 and (mime.startswith("image/") or fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))):
            prompt = (
                "Inspect this customer support image against the customer's claim and order context. "
                "Be neither overly strict on normal smartphone lighting/blur/glare nor overly lenient on wrong items or edits.\n"
                "Return ONLY JSON with keys:\n"
                "- image_category ('damaged_item' | 'intact_return_item' | 'receipt' | 'other')\n"
                "- visible_product_type (string)\n"
                "- matches_ordered_category (boolean)\n"
                "- visual_quality ('clear' | 'slightly_blurry_or_glare' | 'unreadable')\n"
                "- defect_or_condition_visible (string)\n"
                "- tags_or_accessories_visible (boolean)\n"
                "- digital_tampering_indicators ('none' | 'suspect_edit_or_overlay' | 'confirmed_stock_or_forgery')\n"
                "- tampering_detected (boolean: true ONLY if digital_tampering_indicators == 'confirmed_stock_or_forgery')\n"
                "- vlm_description (detailed 2-sentence description of visible item, condition/damage, or receipt order_id/amount/date).\n"
                f"Customer claim: {customer_description or 'N/A'}\n"
                f"Order context: {json.dumps(safe_ctx)}"
            )
            integrity_sig = self.hf_backend.check_photo_integrity(b64) if self.hf_backend.is_ready else None
            vlm_res = None
            if self.hf_backend.is_ready and self.hf_backend.vlm_model_id:
                vlm_res = self.hf_backend.inspect_image_vlm(b64, prompt)
            if vlm_res is None and self.vlm_model:
                vlm_res = self._call_ollama_chat(self.vlm_model, prompt, image_b64=b64, json_mode=True)
                if vlm_res and vlm_res.get("vlm_description"):
                    prefix = "calibrated_vlm" if self.is_specialized_vlm else "ollama_vlm"
                    vlm_res["extractor"] = f"{prefix}:{self.vlm_model}"

            if vlm_res and vlm_res.get("vlm_description"):
                dig_ind = str(vlm_res.get("digital_tampering_indicators") or "none").lower()
                vq = str(vlm_res.get("visual_quality") or "clear").lower()
                if dig_ind == "none" and vq in ("slightly_blurry_or_glare", "unreadable"):
                    vlm_res["tampering_detected"] = False
                elif dig_ind == "confirmed_stock_or_forgery":
                    vlm_res["tampering_detected"] = True

                # Fuse dedicated Hugging Face anti-forgery classifier if active
                if integrity_sig:
                    vlm_res["hf_integrity"] = integrity_sig
                    if integrity_sig["tampering_detected"]:
                        vlm_res["digital_tampering_indicators"] = "confirmed_stock_or_forgery"
                        vlm_res["tampering_detected"] = True
                    elif integrity_sig["digital_tampering_indicators"] == "none" and vq in ("slightly_blurry_or_glare", "unreadable"):
                        # Prevents over-strict VLM from flagging real blurry phone photos as tampered
                        vlm_res["digital_tampering_indicators"] = "none"
                        vlm_res["tampering_detected"] = False
                    elif integrity_sig["digital_tampering_indicators"] == "suspect_edit_or_overlay" and dig_ind == "none":
                        vlm_res["digital_tampering_indicators"] = "suspect_edit_or_overlay"
                    vlm_res["extractor"] = f"{vlm_res['extractor']}+hf_integrity"
                return vlm_res

            # If only HF integrity model is installed without a VLM, surface its forgery verdict directly
            if integrity_sig and text_prev.strip():
                return {
                    "image_category": "receipt" if any(w in f"{fname} {text_prev}".lower() for w in ("receipt", "invoice", "bill")) else "damaged_item",
                    "visible_product_type": str(ctx.get("product_category") or "item"),
                    "matches_ordered_category": True,
                    "visual_quality": "clear",
                    "tags_or_accessories_visible": "tags" in text_prev.lower(),
                    "digital_tampering_indicators": integrity_sig["digital_tampering_indicators"],
                    "vlm_description": text_prev.strip(),
                    "tampering_detected": integrity_sig["tampering_detected"],
                    "hf_integrity": integrity_sig,
                    "extractor": f"hf_integrity:{integrity_sig['model']}",
                }

        # Deterministic/metadata fallback when no VLM is pulled or text/mock input is provided
        lower_all = f"{fname} {text_prev}".lower()
        tampered = bool(att.get("tampered")) or any(
            w in lower_all for w in ("forged", "fake", "edited", "tampered", "photoshop")
        )
        blurry_or_weak = any(w in lower_all for w in ("blurry", "unclear", "glare", "dark photo", "unreadable"))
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
            "visible_product_type": str(ctx.get("product_category") or cat),
            "matches_ordered_category": not any(w in lower_all for w in ("mismatch", "wrong item", "different product")),
            "visual_quality": "unreadable" if "unreadable" in lower_all else ("slightly_blurry_or_glare" if blurry_or_weak else "clear"),
            "tags_or_accessories_visible": "tags" in lower_all or "intact" in lower_all,
            "digital_tampering_indicators": "confirmed_stock_or_forgery" if tampered else "none",
            "vlm_description": desc,
            "tampering_detected": tampered,
            "extractor": "metadata_text_parser",
        }

    def _calibrate_score(self, vlm_info: Dict[str, Any], token_overlap: float) -> Optional[float]:
        """Run trained domain calibration head (`models/vlm_calibration.json`) if VLM attributes exist."""
        if not self.calibrator or "weights" not in self.calibrator:
            return None
        weights = self.calibrator["weights"]
        bias = float(self.calibrator.get("bias", 0.0))
        vq = str(vlm_info.get("visual_quality") or "clear")
        dig = str(vlm_info.get("digital_tampering_indicators") or "none")
        feats = {
            "matches_ordered_category": 1.0 if vlm_info.get("matches_ordered_category", True) else 0.0,
            "is_intact_valid_return": 1.0 if vlm_info.get("image_category") == "intact_return_item" else 0.0,
            "tags_or_accessories_visible": 1.0 if vlm_info.get("tags_or_accessories_visible", False) else 0.0,
            "visual_quality_clear": 1.0 if vq == "clear" else 0.0,
            "visual_quality_blurry": 1.0 if vq == "slightly_blurry_or_glare" else 0.0,
            "visual_quality_unreadable": 1.0 if vq == "unreadable" else 0.0,
            "tampering_suspect": 1.0 if dig == "suspect_edit_or_overlay" else 0.0,
            "tampering_confirmed": 1.0 if vlm_info.get("tampering_detected", False) else 0.0,
            "token_overlap_ratio": max(0.0, min(1.0, float(token_overlap))),
            "is_receipt": 1.0 if vlm_info.get("image_category") == "receipt" else 0.0,
        }
        z = bias + sum(float(weights.get(k, 0.0)) * feats.get(k, 0.0) for k in weights)
        z = max(-30.0, min(30.0, z))
        return round(1.0 / (1.0 + math.exp(-z)), 3)

    def _score_damaged_genuineness(
        self,
        vlm_description: str,
        customer_description: str,
        order_context: Optional[Dict[str, Any]],
        tampered: bool,
        vlm_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, bool, str]:
        """Branch A: Calibrated item/damage photo scoring against claim & order context."""
        if tampered:
            return 0.05, False, "Visual tampering/forgery detected in image."

        info = vlm_info or {}
        if info.get("matches_ordered_category") is False:
            vis_type = info.get("visible_product_type") or "different item"
            return 0.24, False, f"Image shows '{vis_type}', which does not match the ordered product category."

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

        # Compute token overlap first (used both as calibrator signal & fallback)
        cust_tokens = set(re.findall(r"[a-z0-9]+", f"{customer_description} {ctx.get('product_category', '')} {ctx.get('reported_defect', '')}".lower()))
        vlm_tokens = set(re.findall(r"[a-z0-9]+", vlm_description.lower()))
        stop = {"the", "a", "an", "is", "are", "from", "my", "with", "image", "photo", "showing", "and", "in", "of", "for", "item", "damaged"}
        cust_kw = cust_tokens - stop
        vlm_kw = vlm_tokens - stop
        overlap = len(cust_kw & vlm_kw)
        union = max(len(cust_kw | vlm_kw), 1)
        jaccard = overlap / union

        # If blurry/unreadable real photo -> return 'weak' (0.42..0.48) so user can re-upload instead of fraud reject
        vq = str(info.get("visual_quality") or "clear").lower()
        if vq in ("slightly_blurry_or_glare", "unreadable"):
            cal = self._calibrate_score(info, jaccard)
            score = min(0.55, max(0.38, cal if cal is not None else 0.45))
            return round(score, 3), False, "Photo has glare or blur making key details unclear; please upload a clearer image."

        if non_breakage_return and info.get("matches_ordered_category", True):
            cal = self._calibrate_score(
                {**info, "image_category": "intact_return_item"},
                max(jaccard, 0.55),
            )
            score = max(0.78, cal) if cal is not None else 0.84
            return round(score, 3), True, "Intact product photo supports return and condition verification."

        # If structured VLM attributes came from real VLM + calibrator is loaded, use calibrated score directly
        if str(info.get("extractor", "")).startswith(("hf_vlm:", "calibrated_vlm:", "ollama_vlm:")) and self.calibrator:
            cal = self._calibrate_score(info, max(jaccard, 0.60 if overlap >= 1 else 0.25))
            if cal is not None:
                matches = cal >= 0.60
                rationale = (
                    "Calibrated VLM attributes confirm alignment with claim and order."
                    if matches
                    else "Calibrated VLM attributes indicate weak or ambiguous visual evidence."
                )
                return cal, matches, rationale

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

        # Deterministic semantic/keyword overlap fallback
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
        if self.vlm_model or os.environ.get("USE_OLLAMA_MATCHING") == "1":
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
        ctx = order_context or {}

        for idx, att in enumerate(attachments):
            fname = str(att.get("filename") or att.get("type") or f"attachment_{idx}")
            info = self._describe_image(
                att,
                fname,
                customer_description=customer_description,
                order_context=ctx,
            )
            cat = info["image_category"]
            vlm_desc = info["vlm_description"]
            tampered = bool(info.get("tampering_detected", False))
            extractor = info.get("extractor", "metadata_text_parser")

            if cat == "receipt":
                if att.get("content_base64") and self.hf_backend.is_ready and self.hf_backend.receipt_model_id:
                    florence_out = self.hf_backend.extract_receipt_florence(str(att["content_base64"]))
                    if florence_out:
                        vlm_desc = f"{vlm_desc} {florence_out}".strip()
                        extractor = f"{extractor}+hf_receipt"
                csp_fields = self._extract_receipt_csp_via_llm(vlm_desc)
                merged_csp_fields.update(csp_fields)
                vq = str(info.get("visual_quality") or "clear").lower()
                # Check receipt order/amount consistency against DB order context (prevents 'too easy' wrong-order receipts)
                expected_oid = str(ctx.get("order_id") or "").upper()
                got_oid = str(csp_fields.get("order_id") or "").upper()
                order_mismatch = bool(expected_oid and got_oid and expected_oid != got_oid)
                if tampered:
                    verified = False
                    genuineness_score = 0.05
                    outcome = "refutes_claim"
                    contradicts = False
                elif order_mismatch:
                    verified = False
                    genuineness_score = 0.24
                    outcome = "refutes_claim"
                    contradicts = True
                elif vq == "unreadable":
                    verified = False
                    genuineness_score = 0.44
                    outcome = "inconclusive"
                    contradicts = False
                else:
                    verified = True
                    genuineness_score = 0.92
                    outcome = "supports_claim"
                    contradicts = False

                summaries.append(f"[receipt: {vlm_desc} | extracted_csp={csp_fields}]")
                observations.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db" if verified else "submitted_photo_video_unverified",
                        field="evidence_verification_status",
                        outcome=outcome,
                        metadata_tampered=tampered,
                        contradicts_db=contradicts,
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
                # Damaged / intact return item photo branch: calibrated scoring vs claim & order
                gen_score, matches, rationale = self._score_damaged_genuineness(
                    vlm_desc, customer_description, ctx, tampered, vlm_info=info
                )
                verified = bool(att.get("verified", (not tampered and gen_score >= 0.60)))
                outcome = "refutes_claim" if (tampered or gen_score < 0.35) else ("supports_claim" if gen_score >= 0.60 else "inconclusive")
                sum_tag = "intact_return_item" if (cat == "intact_return_item" or "intact" in rationale.lower()) else "item_photo"
                summaries.append(f"[{sum_tag}: {vlm_desc} | genuineness={gen_score:.2f}]")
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
                    "extractor": f"{extractor}+calibrator" if self.calibrator else extractor,
                })

        return processed_atts, observations, " ".join(summaries), merged_csp_fields
