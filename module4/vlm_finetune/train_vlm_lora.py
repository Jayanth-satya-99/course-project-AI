"""
Domain-Specific QLoRA / MLX VLM Fine-Tuning Runner (`Qwen2.5-VL`)
=================================================================
Fine-tunes a specialized VLM (`claims-vlm`) on `data/vlm_finetune_train.jsonl`
and real collected claim images (`image_path` per sample) using either:
  - `--backend unsloth` / `--backend peft` (GPU / Google Colab: Qwen2.5-VL-3B/7B QLoRA)
  - `--backend mlx` (Apple Silicon Mac via `mlx_vlm.lora`)
  - `--dry-run` (validates dataset format & writes Ollama `Modelfile.claims-vlm`)

Usage:
  1. Prepare/extend `data/vlm_finetune_train.jsonl` with real `"images": ["/abs/path/img.jpg"]`
  2. Train QLoRA:
       python3 -m module4.vlm_finetune.train_vlm_lora --backend peft --model Qwen/Qwen2.5-VL-3B-Instruct
     OR on Apple Silicon:
       python3 -m module4.vlm_finetune.train_vlm_lora --backend mlx --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit
  3. Import into Ollama:
       ollama create claims-vlm -f models/Modelfile.claims-vlm
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent.parent


def validate_dataset(train_path: Path, val_path: Path) -> Dict[str, Any]:
    if not train_path.exists() or not val_path.exists():
        from module4.vlm_finetune.build_vlm_dataset import main as build_main
        build_main()

    def _check(p: Path) -> Dict[str, Any]:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        with_images = sum(1 for r in rows if r.get("images"))
        labels: Dict[str, int] = {}
        for r in rows:
            lbl = (r.get("metadata") or {}).get("expected_label", "unknown")
            labels[lbl] = labels.get(lbl, 0) + 1
        return {"rows": len(rows), "rows_with_real_images": with_images, "label_counts": labels}

    return {"train": _check(train_path), "val": _check(val_path)}


def export_ollama_modelfile(adapter_or_gguf: str | None = None, base_model: str = "qwen2.5vl:7b") -> Path:
    mf_path = ROOT / "models" / "Modelfile.claims-vlm"
    existing = mf_path.read_text(encoding="utf-8") if mf_path.exists() else ""
    if adapter_or_gguf and adapter_or_gguf.endswith(".gguf"):
        updated = existing.replace(f"FROM {base_model}", f"FROM {adapter_or_gguf}")
        mf_path.write_text(updated, encoding="utf-8")
    elif adapter_or_gguf:
        if "ADAPTER " not in existing:
            mf_path.write_text(existing + f"\nADAPTER {adapter_or_gguf}\n", encoding="utf-8")
    return mf_path


def run_peft_qlora(model_id: str, train_path: Path, val_path: Path, output_dir: Path, epochs: int) -> None:
    try:
        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
            TrainingArguments,
            Trainer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PEFT/Transformers/PyTorch GPU dependencies missing locally. "
            "Install with: pip install torch transformers peft datasets bitsandbytes accelerate qwen-vl-utils"
        ) from exc

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    ds = load_dataset("json", data_files={"train": str(train_path), "validation": str(val_path)})
    train_real = ds["train"].filter(lambda x: bool(x.get("images")))
    if len(train_real) == 0:
        raise ValueError(
            "No real image paths found in 'images' field of dataset. "
            "Attach real claim/receipt image paths before running pixel-level VLM LoRA training."
        )

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [processor.apply_chat_template(b["messages"], tokenize=False) for b in batch]
        from PIL import Image  # type: ignore
        imgs = [Image.open(b["images"][0]).convert("RGB") for b in batch]
        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        inputs["labels"] = inputs["input_ids"].clone()
        return inputs

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_real, data_collator=_collate)
    trainer.train()
    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
    export_ollama_modelfile(str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune domain-specific claims VLM (QLoRA / MLX)")
    parser.add_argument("--backend", choices=["dry-run", "peft", "mlx"], default="dry-run")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output-dir", default=str(ROOT / "models" / "claims-vlm-lora"))
    args = parser.parse_args()

    train_p = ROOT / "data" / "vlm_finetune_train.jsonl"
    val_p = ROOT / "data" / "vlm_finetune_val.jsonl"
    stats = validate_dataset(train_p, val_p)
    print("Dataset validation:", json.dumps(stats, indent=2))

    if args.backend == "dry-run":
        mf = export_ollama_modelfile()
        print(f"Dry-run complete. Specialized Ollama Modelfile ready at: {mf}")
        return

    if args.backend == "mlx":
        cmd = [
            sys.executable, "-m", "mlx_vlm.lora",
            "--model-path", args.model,
            "--dataset-path", str(train_p),
            "--output-path", args.output_dir,
            "--epochs", str(args.epochs),
            "--lora-rank", "16",
        ]
        print("Running Apple Silicon MLX LoRA:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    run_peft_qlora(args.model, train_p, val_p, Path(args.output_dir), args.epochs)


if __name__ == "__main__":
    main()
