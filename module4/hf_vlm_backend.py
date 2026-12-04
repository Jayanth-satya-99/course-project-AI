"""
Module 4 — Local Hugging Face Vision Inference Backend (module4/hf_vlm_backend.py)
=================================================================================
Loads open-weight Hugging Face vision checkpoints locally on your laptop
(Apple Silicon MPS or CPU, or NVIDIA CUDA) for offline inference:

1. Claim Integrity / Anti-Forgery Classifier (default: `obuladinnesai/claim-photo-integrity-detector-v1`)
   - Separates real smartphone shots (`real`) from AI-generated / edited images (`ai_generated`)
   - Calibrated 3-band threshold:
       ai_prob >= 0.85 -> confirmed_stock_or_forgery (tampered=True)
       0.55 <= ai_prob < 0.85 -> suspect_edit_or_overlay (review / weak)
       ai_prob < 0.55 -> none (genuine camera shot)

2. Local Vision-Language Model (`HF_VLM_MODEL`, e.g. `Qwen/Qwen2.5-VL-3B-Instruct`
   or local fine-tuned LoRA dir `models/claims-vlm-lora`)
   - Inspects image against `customer_description` & `order_context` into structured JSON.

3. Receipt / Invoice Specialist (`HF_RECEIPT_MODEL`, e.g. `Falconsai/florence-2-invoice`)
   - Optional local invoice parser when an uploaded image is categorized as a receipt.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from shared.env_loader import load_env


DEFAULT_HF_INTEGRITY_MODEL = "obuladinnesai/claim-photo-integrity-detector-v1"
DEFAULT_HF_VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_HF_RECEIPT_MODEL = "Falconsai/florence-2-invoice"


def check_hf_dependencies() -> Dict[str, Any]:
    """Return availability flags for local PyTorch/Transformers/Pillow inference."""
    status: Dict[str, Any] = {
        "torch": False,
        "transformers": False,
        "pillow": False,
        "mps_available": False,
        "cuda_available": False,
        "device": "cpu",
        "ready": False,
    }
    try:
        import torch  # type: ignore
        status["torch"] = True
        status["cuda_available"] = bool(torch.cuda.is_available())
        mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        status["mps_available"] = mps_avail
        status["device"] = "cuda" if status["cuda_available"] else ("mps" if mps_avail else "cpu")
    except Exception:
        pass
    try:
        import transformers  # type: ignore  # noqa: F401
        status["transformers"] = True
    except Exception:
        pass
    try:
        from PIL import Image  # type: ignore  # noqa: F401
        status["pillow"] = True
    except Exception:
        pass
    status["ready"] = bool(status["torch"] and status["transformers"] and status["pillow"])
    return status


def _decode_base64_to_pil(image_b64: str) -> Any:
    from PIL import Image  # type: ignore

    raw = image_b64.split(",", 1)[-1]
    data = base64.b64decode(raw)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class LocalHFVisionEngine:
    """Lazy-loading local Hugging Face inference runner for claim images & receipts."""

    def __init__(
        self,
        integrity_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        receipt_model: Optional[str] = None,
        hf_token: Optional[str] = None,
    ):
        load_env()
        self.integrity_model_id = (
            os.environ.get("HF_INTEGRITY_MODEL", integrity_model if integrity_model is not None else DEFAULT_HF_INTEGRITY_MODEL)
        ).strip()
        self.vlm_model_id = (os.environ.get("HF_VLM_MODEL", vlm_model or "")).strip()
        self.receipt_model_id = (os.environ.get("HF_RECEIPT_MODEL", receipt_model or "")).strip()
        self.hf_token = (
            hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or None
        )
        self.enabled = os.environ.get("USE_HF_VISION", "1") != "0"

        self._deps = check_hf_dependencies()
        self._integrity_pipe: Any = None
        self._vlm_model: Any = None
        self._vlm_processor: Any = None
        self._receipt_model: Any = None
        self._receipt_processor: Any = None

    @property
    def is_ready(self) -> bool:
        return bool(self.enabled and self._deps["ready"])

    @property
    def device(self) -> str:
        return str(self._deps.get("device", "cpu"))

    def status_dict(self) -> Dict[str, Any]:
        return {
            "hf_deps_installed": self._deps["ready"],
            "hf_device": self.device,
            "hf_token_configured": bool(self.hf_token),
            "hf_integrity_model": self.integrity_model_id or None,
            "hf_vlm_model": self.vlm_model_id or None,
            "hf_receipt_model": self.receipt_model_id or None,
        }

    def _ensure_integrity_pipe(self) -> Any:
        if self._integrity_pipe is not None:
            return self._integrity_pipe
        if not self.is_ready or not self.integrity_model_id:
            return None
        from transformers import pipeline  # type: ignore

        dev: Any = 0 if self.device == "cuda" else (-1 if self.device == "cpu" else "mps")
        self._integrity_pipe = pipeline(
            "image-classification",
            model=self.integrity_model_id,
            device=dev,
            token=self.hf_token,
        )
        return self._integrity_pipe

    def check_photo_integrity(self, image_b64: str) -> Optional[Dict[str, Any]]:
        """
        Run local HF integrity classifier (`real` vs `ai_generated`) on image_b64.
        Returns calibrated tampering signal without flagging normal smartphone blur as fraud.
        """
        if not image_b64 or not self.is_ready or not self.integrity_model_id:
            return None
        try:
            pipe = self._ensure_integrity_pipe()
            if pipe is None:
                return None
            img = _decode_base64_to_pil(image_b64)
            preds = pipe(img)
            scores = {str(p["label"]).lower(): float(p["score"]) for p in preds}
            real_prob = scores.get("real", scores.get("authentic", 0.0))
            ai_prob = scores.get("ai_generated", scores.get("fake", scores.get("forged", 1.0 - real_prob)))

            if ai_prob >= 0.85:
                ind = "confirmed_stock_or_forgery"
                tampered = True
            elif ai_prob >= 0.55:
                ind = "suspect_edit_or_overlay"
                tampered = False
            else:
                ind = "none"
                tampered = False

            return {
                "model": self.integrity_model_id,
                "real_prob": round(real_prob, 4),
                "ai_generated_prob": round(ai_prob, 4),
                "digital_tampering_indicators": ind,
                "tampering_detected": tampered,
            }
        except Exception:
            return None

    def _ensure_vlm(self) -> bool:
        if self._vlm_model is not None and self._vlm_processor is not None:
            return True
        if not self.is_ready or not self.vlm_model_id:
            return False
        import torch  # type: ignore
        from transformers import AutoProcessor  # type: ignore

        model_path_or_id = self.vlm_model_id
        is_lora_dir = Path(model_path_or_id).exists() and (Path(model_path_or_id) / "adapter_config.json").exists()

        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration  # type: ignore
            cls = Qwen2_5_VLForConditionalGeneration
        except Exception:
            from transformers import AutoModelForImageTextToText  # type: ignore
            cls = AutoModelForImageTextToText

        if is_lora_dir:
            from peft import PeftConfig, PeftModel  # type: ignore
            peft_cfg = PeftConfig.from_pretrained(model_path_or_id, token=self.hf_token)
            base_id = peft_cfg.base_model_name_or_path
            base_model = cls.from_pretrained(base_id, torch_dtype=dtype, token=self.hf_token)
            self._vlm_model = PeftModel.from_pretrained(base_model, model_path_or_id, token=self.hf_token).to(self.device)
            self._vlm_processor = AutoProcessor.from_pretrained(base_id, token=self.hf_token)
        else:
            self._vlm_model = cls.from_pretrained(model_path_or_id, torch_dtype=dtype, token=self.hf_token).to(self.device)
            self._vlm_processor = AutoProcessor.from_pretrained(model_path_or_id, token=self.hf_token)
        self._vlm_model.eval()
        return True

    def inspect_image_vlm(
        self,
        image_b64: str,
        prompt: str,
        max_new_tokens: int = 320,
    ) -> Optional[Dict[str, Any]]:
        """Run local Hugging Face Qwen2.5-VL (or fine-tuned LoRA checkpoint) on image_b64."""
        if not image_b64 or not self.is_ready or not self.vlm_model_id:
            return None
        try:
            if not self._ensure_vlm():
                return None
            import torch  # type: ignore

            img = _decode_base64_to_pil(image_b64)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self._vlm_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._vlm_processor(
                text=[text],
                images=[img],
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                generated_ids = self._vlm_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[1]
            decoded = self._vlm_processor.batch_decode(
                generated_ids[:, prompt_len:], skip_special_tokens=True
            )[0]
            parsed = _extract_json_block(decoded)
            if parsed:
                parsed["extractor"] = f"hf_vlm:{self.vlm_model_id}"
            return parsed
        except Exception:
            return None

    def extract_receipt_florence(self, image_b64: str) -> Optional[str]:
        """Optional local Hugging Face receipt parser (`Falconsai/florence-2-invoice`)."""
        if not image_b64 or not self.is_ready or not self.receipt_model_id:
            return None
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoProcessor  # type: ignore

            if self._receipt_model is None:
                dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
                self._receipt_processor = AutoProcessor.from_pretrained(
                    self.receipt_model_id, trust_remote_code=True, token=self.hf_token
                )
                self._receipt_model = AutoModelForCausalLM.from_pretrained(
                    self.receipt_model_id, torch_dtype=dtype, trust_remote_code=True, token=self.hf_token
                ).to(self.device)
                self._receipt_model.eval()

            img = _decode_base64_to_pil(image_b64)
            prompt = "<invoice>"
            inputs = self._receipt_processor(
                text=prompt, images=img, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                generated_ids = self._receipt_model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=512,
                    num_beams=3,
                    do_sample=False,
                )
            text = self._receipt_processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]
            parsed = self._receipt_processor.post_process_generation(
                text, task=prompt, image_size=(img.width, img.height)
            )
            return json.dumps(parsed) if not isinstance(parsed, str) else parsed
        except Exception:
            return None
