"""
Module 4D — Offline CQL Training Script (train_cql.py).
Sweeps alpha in [0.2, 0.5, 1.0, 2.0] on data/offline_train.jsonl,
validates on a held-out validation split, and freezes best weights to models/cql_policy.pt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from module4.cql_agent import DiscreteCQLPolicy, DiscreteCQLTrainer, _PureMLP
from module4.schemas import RLAction


def train_and_save(
    train_path: str | None = None,
    out_path: str | None = None,
    alphas: List[float] | None = None,
    epochs: int = 50,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    t_path = Path(train_path) if train_path else (root / "data" / "offline_train.jsonl")
    m_path = Path(out_path) if out_path else (root / "models" / "cql_policy.pt")
    m_path.parent.mkdir(parents=True, exist_ok=True)

    transitions = [
        json.loads(line)
        for line in t_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Split 85% train / 15% validation by episode_id
    val_start_ep = int(max(t["episode_id"] for t in transitions) * 0.85)
    train_trs = [t for t in transitions if t["episode_id"] < val_start_ep]
    val_trs = [t for t in transitions if t["episode_id"] >= val_start_ep]

    trainer = DiscreteCQLTrainer(seed=42)
    best_ckpt = None
    best_score = (float("-inf"), float("-inf"), float("inf"))
    alpha_list = alphas or [0.05, 0.2, 0.5, 1.0]

    from module4.benchmark_rl import evaluate_policy_on_episodes
    from module4.persona_simulator import PERSONAS, SymbolicClaimSimulator

    val_sim = SymbolicClaimSimulator(seed=99)
    val_episodes = [
        {"episode_id": 10000 + i, "persona": PERSONAS[i % len(PERSONAS)]}
        for i in range(44)
    ]

    for alpha in alpha_list:
        ckpt, losses = trainer.train(train_trs, alpha=alpha, epochs=epochs, batch_size=64)
        mlp = _PureMLP()
        mlp.load_state_dict_json(ckpt["weights"])
        pol = DiscreteCQLPolicy.__new__(DiscreteCQLPolicy)
        pol.path = m_path
        pol.mlp = mlp
        pol.alpha = alpha
        pol.name = "DiscreteCQL"
        metrics = evaluate_policy_on_episodes(val_sim, pol, val_episodes)
        comply_ok = 1 if metrics.policy_compliance_rate >= 98.0 else 0
        score = (comply_ok, metrics.mean_reward, -metrics.escalation_frequency)
        if score > best_score:
            best_score = score
            best_ckpt = ckpt
            best_metrics = metrics

    assert best_ckpt is not None
    m_path.write_text(json.dumps(best_ckpt), encoding="utf-8")
    return {
        "saved_path": str(m_path),
        "best_alpha": best_ckpt["alpha"],
        "initial_loss": best_ckpt["loss_curve"][0],
        "final_loss": best_ckpt["loss_curve"][-1],
        "val_positive_match": best_metrics.mean_reward,
        "val_compliance": best_metrics.policy_compliance_rate,
        "val_escalation": best_metrics.escalation_frequency,
    }


if __name__ == "__main__":
    summary = train_and_save()
    print(json.dumps(summary, indent=2))
