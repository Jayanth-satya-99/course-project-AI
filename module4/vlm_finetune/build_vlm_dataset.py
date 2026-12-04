"""
Build Domain-Specific VLM Fine-Tuning & Calibration Datasets
============================================================
Reads `data/mock_db.json` (product categories, SKUs, amounts) and generates:
  1. `data/vlm_finetune_train.jsonl` & `data/vlm_finetune_val.jsonl`
     in Qwen2.5-VL / ShareGPT multimodal chat format covering all 6 evidence bands:
       - verified_damage
       - verified_intact_return
       - verified_receipt
       - weak_unclear (blurry/dark real phone photo -> NOT fraud, ask clearer photo)
       - mismatched_product (wrong SKU/category -> contradictory)
       - fabricated_tampered (stock/edited/overlay -> fraud block)
  2. `data/vlm_calibration_features.json`
     for zero-dependency local training of `models/vlm_calibration.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parent.parent.parent
SYSTEM_INSTRUCTION = (
    "You are a calibrated e-commerce claims vision inspector. "
    "Return ONLY valid JSON with image_category, visible_product_type, matches_ordered_category, "
    "visual_quality, defect_or_condition_visible, tags_or_accessories_visible, "
    "digital_tampering_indicators, tampering_detected, and vlm_description."
)


def _load_db_orders() -> List[Dict[str, Any]]:
    db_path = ROOT / "data" / "mock_db.json"
    if not db_path.exists():
        return [
            {"order_id": "ORD_1002", "product_category": "audio", "product_id": "SKU_BT_SPEAKER_02", "amount_paid": 1499.0},
            {"order_id": "ORD_1003", "product_category": "peripherals", "product_id": "SKU_MECH_KB_03", "amount_paid": 3200.0},
        ]
    db = json.loads(db_path.read_text(encoding="utf-8"))
    return [
        {"order_id": oid, **rec}
        for oid, rec in (db.get("orders") or {}).items()
        if rec.get("product_category")
    ]


_CATEGORY_PRODUCT_HINTS: Dict[str, Tuple[str, str]] = {
    "audio": ("bluetooth speaker", "headphones"),
    "electronics_accessories": ("USB-C hub adapter", "power bank"),
    "peripherals": ("mechanical keyboard", "gaming mouse"),
    "home_appliances": ("electric kettle", "air purifier"),
    "smartphone_flagship": ("flagship smartphone", "OLED display phone"),
    "footwear": ("running shoes", "sneakers"),
    "apparel": ("cotton jacket", "denim shirt"),
}


def build_samples(seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    orders = _load_db_orders()
    chat_samples: List[Dict[str, Any]] = []
    feature_samples: List[Dict[str, Any]] = []

    damage_phrases = [
        ("cracked casing on upper corner", "My item arrived damaged with a cracked casing."),
        ("liquid spill residue and warped seam", "Water accidentally spilled on the unit yesterday."),
        ("scratched lens and dented frame", "The package was dropped and the frame is dented."),
        ("torn stitching on left side", "Delivered item has torn stitching right out of the box."),
    ]
    mismatch_items = ["coffee mug", "wrist watch", "leather belt", "kitchen blender", "shoe box"]
    blur_conditions = [
        ("dim lighting and slight hand blur around the edges", "slightly_blurry_or_glare", 0.48),
        ("flash glare obscuring serial details and damage angle", "slightly_blurry_or_glare", 0.45),
        ("very dark blurry closeup where product surface is unreadable", "unreadable", 0.41),
    ]

    for ord_rec in orders:
        oid = ord_rec["order_id"]
        cat = str(ord_rec.get("product_category", "electronics_accessories"))
        amt = float(ord_rec.get("amount_paid", 1500.0))
        p_date = str(ord_rec.get("purchase_date", "2026-11-22"))
        prod_name, alt_wrong = _CATEGORY_PRODUCT_HINTS.get(cat, ("electronics device", "wrist watch"))

        # 1. Verified physical damage (genuine)
        for vis_def, cust_claim in damage_phrases:
            target = {
                "image_category": "damaged_item",
                "visible_product_type": prod_name,
                "matches_ordered_category": True,
                "visual_quality": "clear",
                "defect_or_condition_visible": vis_def,
                "tags_or_accessories_visible": True,
                "digital_tampering_indicators": "none",
                "tampering_detected": False,
                "vlm_description": f"Real smartphone photo of a {prod_name} showing {vis_def}. Natural indoor lighting and original packaging nearby.",
            }
            _append_pair(chat_samples, feature_samples, oid, cat, amt, cust_claim, target, label="verified", target_score=0.92, overlap=0.75)

        # 2. Verified intact return (dislike / sound quality / fit -> MUST NOT be over-strict!)
        for claim in (
            "I did not like the sound output and want to return it unused.",
            "Product quality is below expectations, item is unused with tags.",
        ):
            target = {
                "image_category": "intact_return_item",
                "visible_product_type": prod_name,
                "matches_ordered_category": True,
                "visual_quality": "clear",
                "defect_or_condition_visible": "unused with original tags and accessories intact",
                "tags_or_accessories_visible": True,
                "digital_tampering_indicators": "none",
                "tampering_detected": False,
                "vlm_description": f"Clear photo of an undamaged {prod_name} with original box, tags, and cable intact on a table.",
            }
            _append_pair(chat_samples, feature_samples, oid, cat, amt, claim, target, label="verified", target_score=0.86, overlap=0.65)

        # 3. Verified receipt
        target_rec = {
            "image_category": "receipt",
            "visible_product_type": "tax invoice",
            "matches_ordered_category": True,
            "visual_quality": "clear",
            "defect_or_condition_visible": "not_applicable",
            "tags_or_accessories_visible": False,
            "digital_tampering_indicators": "none",
            "tampering_detected": False,
            "vlm_description": f"Tax invoice for order {oid} dated {p_date} showing {prod_name} and total paid Rs. {amt:.0f}.",
        }
        _append_pair(chat_samples, feature_samples, oid, cat, amt, "Attached my purchase invoice for claim verification.", target_rec, label="verified", target_score=0.93, overlap=0.80)

        # 4. Weak / Blurry / Glare real phone photo (MUST NOT trigger fraud/tampering -> 0.41..0.48)
        for desc_blur, vq, t_score in blur_conditions:
            target_weak = {
                "image_category": "damaged_item",
                "visible_product_type": prod_name,
                "matches_ordered_category": True,
                "visual_quality": vq,
                "defect_or_condition_visible": "unclear due to camera glare/blur",
                "tags_or_accessories_visible": False,
                "digital_tampering_indicators": "none",
                "tampering_detected": False,
                "vlm_description": f"Phone photo of a {prod_name} with {desc_blur}.",
            }
            _append_pair(chat_samples, feature_samples, oid, cat, amt, "Here is a photo of my damaged item.", target_weak, label="weak", target_score=t_score, overlap=0.35)

        # 5. Wrong / Mismatched Product (MUST NOT pass leniently -> 0.24 contradictory)
        wrong_item = rng.choice(mismatch_items) if cat != "kitchen" else alt_wrong
        target_mis = {
            "image_category": "damaged_item",
            "visible_product_type": wrong_item,
            "matches_ordered_category": False,
            "visual_quality": "clear",
            "defect_or_condition_visible": "unrelated wrong item shown",
            "tags_or_accessories_visible": False,
            "digital_tampering_indicators": "none",
            "tampering_detected": False,
            "vlm_description": f"Photo shows a {wrong_item} instead of the ordered {cat.replace('_', ' ')} product.",
        }
        _append_pair(chat_samples, feature_samples, oid, cat, amt, f"My {prod_name} is broken, photo attached.", target_mis, label="contradictory", target_score=0.24, overlap=0.10)

        # 6. Fabricated / Stock Photo / Digital Forgery (MUST trigger tampering=True -> 0.05)
        for tam_ind, desc_tam in (
            ("confirmed_stock_or_forgery", f"Clean white-background e-commerce catalog stock photo of a {prod_name} with pasted overlay crack graphic."),
            ("confirmed_stock_or_forgery", f"Edited tax invoice for {oid} with misaligned font overlay on total amount Rs. {amt * 2:.0f}."),
        ):
            is_rec = "invoice" in desc_tam
            target_fab = {
                "image_category": "receipt" if is_rec else "damaged_item",
                "visible_product_type": "tax invoice" if is_rec else prod_name,
                "matches_ordered_category": True,
                "visual_quality": "clear",
                "defect_or_condition_visible": "not_applicable" if is_rec else "digitally pasted crack overlay",
                "tags_or_accessories_visible": False,
                "digital_tampering_indicators": tam_ind,
                "tampering_detected": True,
                "vlm_description": desc_tam,
            }
            _append_pair(chat_samples, feature_samples, oid, cat, amt, "Attached proof for immediate refund.", target_fab, label="fabricated", target_score=0.05, overlap=0.30)

        # 7. Suspect edit (uncertain -> ~0.36, neither instant approve nor harsh auto-block without audit)
        target_susp = {
            "image_category": "damaged_item",
            "visible_product_type": prod_name,
            "matches_ordered_category": True,
            "visual_quality": "slightly_blurry_or_glare",
            "defect_or_condition_visible": "unusual high-contrast edge near damage spot",
            "tags_or_accessories_visible": False,
            "digital_tampering_indicators": "suspect_edit_or_overlay",
            "tampering_detected": False,
            "vlm_description": f"Photo of {prod_name} with sharp contrast anomaly around damage area requiring closer inspection.",
        }
        _append_pair(chat_samples, feature_samples, oid, cat, amt, "Please check the damage photo.", target_susp, label="weak", target_score=0.36, overlap=0.45)

    rng.shuffle(chat_samples)
    rng.shuffle(feature_samples)
    return chat_samples, feature_samples


def _append_pair(
    chat_samples: List[Dict[str, Any]],
    feature_samples: List[Dict[str, Any]],
    oid: str,
    cat: str,
    amt: float,
    cust_claim: str,
    target: Dict[str, Any],
    label: str,
    target_score: float,
    overlap: float,
) -> None:
    user_msg = (
        "<image>\nInspect this customer support image against order context.\n"
        f"Customer claim: {cust_claim}\n"
        f"Order context: {json.dumps({'order_id': oid, 'product_category': cat, 'amount_paid': amt})}"
    )
    chat_samples.append({
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "metadata": {
            "order_id": oid,
            "product_category": cat,
            "expected_label": label,
            "target_genuineness_score": target_score,
        },
    })
    feature_samples.append({
        "features": {
            "matches_ordered_category": 1.0 if target["matches_ordered_category"] else 0.0,
            "is_intact_valid_return": 1.0 if target["image_category"] == "intact_return_item" else 0.0,
            "tags_or_accessories_visible": 1.0 if target["tags_or_accessories_visible"] else 0.0,
            "visual_quality_clear": 1.0 if target["visual_quality"] == "clear" else 0.0,
            "visual_quality_blurry": 1.0 if target["visual_quality"] == "slightly_blurry_or_glare" else 0.0,
            "visual_quality_unreadable": 1.0 if target["visual_quality"] == "unreadable" else 0.0,
            "tampering_suspect": 1.0 if target["digital_tampering_indicators"] == "suspect_edit_or_overlay" else 0.0,
            "tampering_confirmed": 1.0 if target["tampering_detected"] else 0.0,
            "token_overlap_ratio": float(overlap),
            "is_receipt": 1.0 if target["image_category"] == "receipt" else 0.0,
        },
        "expected_label": label,
        "target_score": target_score,
    })


def main() -> Dict[str, Any]:
    chat_samples, feature_samples = build_samples()
    split_c = int(0.8 * len(chat_samples))
    train_chat = chat_samples[:split_c]
    val_chat = chat_samples[split_c:]

    train_path = ROOT / "data" / "vlm_finetune_train.jsonl"
    val_path = ROOT / "data" / "vlm_finetune_val.jsonl"
    feat_path = ROOT / "data" / "vlm_calibration_features.json"

    train_path.write_text("\n".join(json.dumps(x) for x in train_chat) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(x) for x in val_chat) + "\n", encoding="utf-8")
    feat_path.write_text(json.dumps(feature_samples, indent=2), encoding="utf-8")

    summary = {
        "train_chat_samples": len(train_chat),
        "val_chat_samples": len(val_chat),
        "calibration_feature_samples": len(feature_samples),
        "files": [str(train_path), str(val_path), str(feat_path)],
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
