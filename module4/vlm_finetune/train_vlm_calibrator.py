"""
Zero-Dependency Calibrated VLM Attribute Scorer Trainer
=====================================================
Trains a bounded sigmoid calibration head over extracted VLM visual attributes
so genuine clear photos & intact returns verify reliably (>=0.75),
blurry/glare real photos ask nicely (0.40..0.55 = 'weak', NOT fraud),
product mismatches flag contradictions (~0.24), and tampering blocks (~0.05).

Saves weights & validation metrics to `models/vlm_calibration.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parent.parent.parent
FEATURE_NAMES = [
    "matches_ordered_category",
    "is_intact_valid_return",
    "tags_or_accessories_visible",
    "visual_quality_clear",
    "visual_quality_blurry",
    "visual_quality_unreadable",
    "tampering_suspect",
    "tampering_confirmed",
    "token_overlap_ratio",
    "is_receipt",
]


def _sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _band_from_score(score: float, tampering_confirmed: bool) -> str:
    if tampering_confirmed or score < 0.15:
        return "fabricated"
    if score < 0.35:
        return "contradictory"
    if score < 0.65:
        return "weak"
    return "verified"


def train_and_evaluate(
    features_path: Path | None = None,
    out_model_path: Path | None = None,
    epochs: int = 800,
    lr: float = 0.25,
    l2: float = 0.002,
) -> Dict[str, Any]:
    fpath = features_path or (ROOT / "data" / "vlm_calibration_features.json")
    if not fpath.exists():
        from module4.vlm_finetune.build_vlm_dataset import main as build_main
        build_main()

    rows = json.loads(fpath.read_text(encoding="utf-8"))
    split = int(0.8 * len(rows))
    train_rows, val_rows = rows[:split], rows[split:]

    weights = {k: 0.0 for k in FEATURE_NAMES}
    bias = 0.0

    for _ in range(epochs):
        grad_w = {k: 0.0 for k in FEATURE_NAMES}
        grad_b = 0.0
        n = max(len(train_rows), 1)
        for row in train_rows:
            feats = row["features"]
            y = float(row["target_score"])
            z = bias + sum(weights[k] * float(feats.get(k, 0.0)) for k in FEATURE_NAMES)
            pred = _sigmoid(z)
            # Squared error gradient on calibrated sigmoid probability
            err = (pred - y) * pred * (1.0 - pred)
            grad_b += err
            for k in FEATURE_NAMES:
                grad_w[k] += err * float(feats.get(k, 0.0))
        bias -= lr * (grad_b / n)
        for k in FEATURE_NAMES:
            weights[k] -= lr * ((grad_w[k] / n) + l2 * weights[k])

    def _eval(split_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        mae = 0.0
        exact_band = 0
        genuine_total = 0
        too_strict_false_rejects = 0  # genuine verified pushed into mismatch/fabricated or rejected
        bad_total = 0
        too_easy_false_accepts = 0    # mismatch/fabricated wrongly accepted as verified
        for row in split_rows:
            feats = row["features"]
            y = float(row["target_score"])
            exp_lbl = row["expected_label"]
            z = bias + sum(weights[k] * float(feats.get(k, 0.0)) for k in FEATURE_NAMES)
            pred = _sigmoid(z)
            pred_lbl = _band_from_score(pred, bool(feats.get("tampering_confirmed", 0.0) >= 0.5))
            mae += abs(pred - y)
            if pred_lbl == exp_lbl:
                exact_band += 1
            if exp_lbl == "verified":
                genuine_total += 1
                if pred_lbl != "verified":
                    too_strict_false_rejects += 1
            if exp_lbl in ("contradictory", "fabricated"):
                bad_total += 1
                if pred_lbl == "verified":
                    too_easy_false_accepts += 1
        n_s = max(len(split_rows), 1)
        return {
            "count": len(split_rows),
            "mae": round(mae / n_s, 4),
            "band_accuracy": round(exact_band / n_s, 4),
            "too_strict_false_reject_rate": round(too_strict_false_rejects / max(genuine_total, 1), 4),
            "too_easy_false_accept_rate": round(too_easy_false_accepts / max(bad_total, 1), 4),
        }

    train_metrics = _eval(train_rows)
    val_metrics = _eval(val_rows)

    artifact = {
        "model_type": "calibrated_sigmoid_vlm_attribute_scorer",
        "feature_names": FEATURE_NAMES,
        "weights": {k: round(v, 6) for k, v in weights.items()},
        "bias": round(bias, 6),
        "thresholds": {
            "verified_min": 0.65,
            "weak_min": 0.35,
            "contradictory_min": 0.15,
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
    out_p = out_model_path or (ROOT / "models" / "vlm_calibration.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out_p), "train_metrics": train_metrics, "val_metrics": val_metrics}, indent=2))
    return artifact


if __name__ == "__main__":
    train_and_evaluate()
