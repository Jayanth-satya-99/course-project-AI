"""
Module 4 — Local Hugging Face Vision Inference Backend (module4/hf_vlm_backend.py)
=================================================================================
Loads open-weight Hugging Face vision checkpoints ONCE into a thread-safe
process-wide cache (`_HF_MODEL_CACHE`) on Apple Silicon MPS / CUDA / CPU
and reuses the already-loaded weights across every turn, session, and thread.

Supported models:
1. Claim Integrity / Anti-Forgery Classifier (default: `obuladinnesai/claim-photo-integrity-detector-v1`)
2. Local Vision-Language Model (`HF_VLM_MODEL`, e.g. `Qwen/Qwen2.5-VL-3B-Instruct` or LoRA dir)
3. Receipt / Invoice Specialist (`HF_RECEIPT_MODEL`, e.g. `Falconsai/florence-2-invoice`)
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from shared.env_loader import load_env


DEFAULT_HF_INTEGRITY_MODEL = "obuladinnesai/claim-photo-integrity-detector-v1"
DEFAULT_HF_VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_HF_RECEIPT_MODEL = "microsoft/Florence-2-base-ft"

# Thread-safe process-wide model cache so all loaded weights stay pinned in memory
# and are reused on every subsequent request without re-loading from disk/Hub.
_CACHE_LOCK = threading.RLock()
_HF_MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}


def check_hf_dependencies() -> Dict[str, Any]:
    """Return availability flags for local PyTorch/Transformers/Pillow inference."""
    status: Dict[str, Any] = {
        "torch": False,
        "torchvision": False,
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
        import torchvision  # type: ignore  # noqa: F401
        status["torchvision"] = True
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


def _patch_transformers_florence_compat() -> None:
    """Backfill attributes changed/removed in transformers 5.x for Florence-2 remote code."""
    from transformers import PreTrainedModel, PretrainedConfig, PreTrainedTokenizerBase  # type: ignore

    if not hasattr(PretrainedConfig, "forced_bos_token_id"):
        PretrainedConfig.forced_bos_token_id = None
    if not hasattr(PreTrainedTokenizerBase, "additional_special_tokens"):
        PreTrainedTokenizerBase.additional_special_tokens = property(
            lambda self: list(self.special_tokens_map.get("additional_special_tokens") or [])
        )
    if not hasattr(PreTrainedModel, "_supports_sdpa"):
        PreTrainedModel._supports_sdpa = False


def _tie_florence_weights_if_needed(mod: Any) -> None:
    """Re-tie Florence-2 LM head and token embeddings when loaded under transformers 5.x."""
    try:
        lm = getattr(mod, "language_model", None)
        shared_w = lm.model.shared.weight  # type: ignore[union-attr]
        lm.lm_head.weight = shared_w
        lm.model.encoder.embed_tokens.weight = shared_w
        lm.model.decoder.embed_tokens.weight = shared_w
    except Exception:
        pass


def _load_pretrained_cached_first(loader_fn: Any, model_id: str, **kwargs: Any) -> Any:
    """Try loading from the local HF cache first to avoid slow Hub retries, falling back to online."""
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_id, **kwargs)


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
    """Thread-safe local Hugging Face runner that loads each checkpoint once and reuses it."""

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
        with _CACHE_LOCK:
            cached = [f"{role}:{mid}" for role, mid, _ in _HF_MODEL_CACHE.keys()]
        return {
            "hf_deps_installed": self._deps["ready"],
            "torchvision_installed": bool(self._deps.get("torchvision")),
            "hf_device": self.device,
            "hf_token_configured": bool(self.hf_token),
            "hf_integrity_model": self.integrity_model_id or None,
            "hf_vlm_model": self.vlm_model_id or None,
            "hf_receipt_model": self.receipt_model_id or None,
            "cached_models": cached,
        }

    def preload_all_models(self) -> Dict[str, Any]:
        """Eagerly load all configured Hugging Face models into memory once for reuse."""
        summary: Dict[str, Any] = {
            "integrity_loaded": False,
            "vlm_loaded": False,
            "receipt_loaded": False,
            "errors": {},
        }
        if not self.is_ready:
            summary["errors"]["deps"] = "torch/transformers/pillow not installed"
            return summary

        if self.integrity_model_id:
            try:
                summary["integrity_loaded"] = self._ensure_integrity_pipe() is not None
            except Exception as exc:
                summary["errors"]["integrity"] = str(exc)

        if self.vlm_model_id:
            try:
                summary["vlm_loaded"] = self._ensure_vlm()
            except Exception as exc:
                summary["errors"]["vlm"] = str(exc)

        if self.receipt_model_id:
            try:
                summary["receipt_loaded"] = self._ensure_receipt()
            except Exception as exc:
                summary["errors"]["receipt"] = str(exc)

        return summary

    def _ensure_integrity_pipe(self) -> Any:
        if self._integrity_pipe is not None:
            return self._integrity_pipe
        if not self.is_ready or not self.integrity_model_id:
            return None
        key = ("integrity", self.integrity_model_id, self.device)
        with _CACHE_LOCK:
            if key in _HF_MODEL_CACHE:
                self._integrity_pipe = _HF_MODEL_CACHE[key]
                return self._integrity_pipe
            from transformers import AutoImageProcessor, AutoModelForImageClassification, pipeline  # type: ignore

            dev: Any = 0 if self.device == "cuda" else (-1 if self.device == "cpu" else "mps")
            img_proc = _load_pretrained_cached_first(
                AutoImageProcessor.from_pretrained,
                self.integrity_model_id,
                token=self.hf_token,
            )
            clf_model = _load_pretrained_cached_first(
                AutoModelForImageClassification.from_pretrained,
                self.integrity_model_id,
                token=self.hf_token,
            )
            pipe = pipeline(
                "image-classification",
                model=clf_model,
                image_processor=img_proc,
                device=dev,
            )
            _HF_MODEL_CACHE[key] = pipe
            self._integrity_pipe = pipe
        return self._integrity_pipe

    def check_photo_integrity(self, image_b64: str) -> Optional[Dict[str, Any]]:
        """Run cached local HF integrity classifier (`real` vs `ai_generated`) on image_b64."""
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
        key = ("vlm", self.vlm_model_id, self.device)
        with _CACHE_LOCK:
            if key in _HF_MODEL_CACHE:
                self._vlm_model, self._vlm_processor = _HF_MODEL_CACHE[key]
                return True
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
                base_model = _load_pretrained_cached_first(
                    cls.from_pretrained, base_id, dtype=dtype, token=self.hf_token
                )
                vlm_model = PeftModel.from_pretrained(base_model, model_path_or_id, token=self.hf_token).to(self.device)
                vlm_processor = _load_pretrained_cached_first(
                    AutoProcessor.from_pretrained, base_id, token=self.hf_token
                )
            else:
                vlm_model = _load_pretrained_cached_first(
                    cls.from_pretrained, model_path_or_id, dtype=dtype, token=self.hf_token
                ).to(self.device)
                vlm_processor = _load_pretrained_cached_first(
                    AutoProcessor.from_pretrained, model_path_or_id, token=self.hf_token
                )
            vlm_model.eval()
            _HF_MODEL_CACHE[key] = (vlm_model, vlm_processor)
            self._vlm_model, self._vlm_processor = vlm_model, vlm_processor
        return True

    def inspect_image_vlm(
        self,
        image_b64: str,
        prompt: str,
        max_new_tokens: int = 320,
    ) -> Optional[Dict[str, Any]]:
        """Run cached local Hugging Face Qwen2.5-VL (or fine-tuned LoRA checkpoint) on image_b64."""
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

    def _ensure_receipt(self) -> bool:
        if self._receipt_model is not None and self._receipt_processor is not None:
            return True
        if not self.is_ready or not self.receipt_model_id:
            return False
        # Falconsai/florence-2-invoice ships incomplete LoRA-only weights with a mismatched
        # config on HF Hub; resolve it cleanly to microsoft/Florence-2-base-ft (<OCR>).
        target_id = (
            DEFAULT_HF_RECEIPT_MODEL
            if self.receipt_model_id.rstrip("/") == "Falconsai/florence-2-invoice"
            else self.receipt_model_id
        )
        key = ("receipt", target_id, self.device)
        with _CACHE_LOCK:
            if key in _HF_MODEL_CACHE:
                self._receipt_model, self._receipt_processor = _HF_MODEL_CACHE[key]
                return True
            import torch  # type: ignore
            import transformers  # type: ignore
            from transformers import AutoModelForCausalLM, AutoProcessor  # type: ignore

            _patch_transformers_florence_compat()
            dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
            # Silence harmless CLIPImageProcessor deprecation & pre-tie MISSING warnings in
            # transformers 5.x; _tie_florence_weights_if_needed() binds tied weights right after.
            old_verbosity = transformers.utils.logging.get_verbosity()
            transformers.utils.logging.set_verbosity_error()
            try:
                proc = _load_pretrained_cached_first(
                    AutoProcessor.from_pretrained,
                    target_id,
                    trust_remote_code=True,
                    token=self.hf_token,
                )
                mod = _load_pretrained_cached_first(
                    AutoModelForCausalLM.from_pretrained,
                    target_id,
                    dtype=dtype,
                    attn_implementation="eager",
                    trust_remote_code=True,
                    token=self.hf_token,
                )
            finally:
                transformers.utils.logging.set_verbosity(old_verbosity)
            _tie_florence_weights_if_needed(mod)
            mod = mod.to(self.device)
            mod.eval()
            _HF_MODEL_CACHE[key] = (mod, proc)
            _HF_MODEL_CACHE[("receipt", self.receipt_model_id, self.device)] = (mod, proc)
            self._receipt_model, self._receipt_processor = mod, proc
        return True

    def extract_receipt_florence(self, image_b64: str) -> Optional[str]:
        """Run cached local Hugging Face receipt OCR (`microsoft/Florence-2-base-ft`)."""
        if not image_b64 or not self.is_ready or not self.receipt_model_id:
            return None
        try:
            if not self._ensure_receipt():
                return None
            import torch  # type: ignore

            img = _decode_base64_to_pil(image_b64).resize((768, 768))
            prompt = "<OCR>"
            inputs = self._receipt_processor(
                text=prompt, images=img, return_tensors="pt"
            )
            mod_dtype = next(self._receipt_model.parameters()).dtype
            input_ids = inputs["input_ids"].to(self.device)
            pixel_values = inputs["pixel_values"].to(device=self.device, dtype=mod_dtype)
            with torch.no_grad():
                generated_ids = self._receipt_model.generate(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    max_new_tokens=512,
                    num_beams=3,
                    do_sample=False,
                    use_cache=False,
                )
            text = self._receipt_processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]
            parsed = self._receipt_processor.post_process_generation(
                text, task=prompt, image_size=img.size
            )
            if isinstance(parsed, dict) and prompt in parsed:
                return str(parsed[prompt])
            return json.dumps(parsed) if not isinstance(parsed, str) else parsed
        except Exception:
            return None
