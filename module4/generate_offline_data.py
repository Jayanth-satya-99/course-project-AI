"""
Module 4C — Offline Dataset Generator (generate_offline_data.py).
Generates 900 training episodes -> data/offline_train.jsonl
and 250 disjoint held-out test episodes -> data/offline_test_episodes.json.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from module4.baselines import (
    AlwaysEscalateUncertainPolicy,
    ApproveIfDocsProvidedPolicy,
    MinimaxOnlyPolicy,
)
from module4.persona_simulator import PERSONAS, SymbolicClaimSimulator
from module4.schemas import RLAction, RLDecision, RL_ACTION_TO_PLANNER_GOAL


class _EpsGreedyExplorerPolicy:
    name = "EpsGreedyExplorer"

    def __init__(self, rng: random.Random, eps: float = 0.35, unmasked: bool = False):
        self.rng = rng
        self.eps = eps
        self.unmasked = unmasked
        self.minimax = MinimaxOnlyPolicy()

    def select_action(self, state_vec: List[float], legal_mask: List[int], context: Dict[str, Any] | None = None) -> RLDecision:
        choices = list(range(6)) if self.unmasked else [i for i, m in enumerate(legal_mask) if m == 1]
        if not choices:
            choices = [int(RLAction.ESCALATE)]
        mm_dec = self.minimax.select_action(state_vec, legal_mask, context)
        mm_act = int(mm_dec.chosen_action)
        if self.rng.random() < self.eps:
            act = RLAction(self.rng.choice(choices))
        else:
            act = mm_dec.chosen_action
        b_prob = (self.eps / len(choices) if int(act) in choices else 0.0) + (
            (1.0 - self.eps) if int(act) == mm_act else 0.0
        )
        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
            behavior_prob=round(min(max(b_prob, 1e-4), 1.0), 6),
        )


def generate_datasets(
    n_train: int = 900,
    n_test: int = 250,
    seed: int = 42,
    out_dir: str | None = None,
) -> Dict[str, Any]:
    root = Path(out_dir) if out_dir else (Path(__file__).resolve().parent.parent / "data")
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sim = SymbolicClaimSimulator(seed=seed)

    p_esc = AlwaysEscalateUncertainPolicy()
    p_doc = ApproveIfDocsProvidedPolicy()
    p_mm = _EpsGreedyExplorerPolicy(rng, eps=0.35, unmasked=False)
    p_exp = _EpsGreedyExplorerPolicy(rng, eps=0.80, unmasked=True)

    train_path = root / "offline_train.jsonl"
    test_path = root / "offline_test_episodes.json"

    n_transitions = 0
    action_counts = {i: 0 for i in range(6)}

    with train_path.open("w", encoding="utf-8") as f:
        for ep_id in range(n_train):
            r = rng.random()
            if r < 0.25:
                pol, unmasked = p_esc, False
            elif r < 0.50:
                pol, unmasked = p_doc, True
            elif r < 0.85:
                pol, unmasked = p_mm, False
            else:
                pol, unmasked = p_exp, True

            persona = PERSONAS[ep_id % len(PERSONAS)]
            res = sim.rollout_episode(ep_id, pol, persona=persona, allow_unmasked=unmasked)
            for tr in res["transitions"]:
                action_counts[tr["action"]] += 1
                n_transitions += 1
                f.write(json.dumps(tr) + "\n")

    test_episodes: List[Dict[str, Any]] = []
    for offset in range(n_test):
        ep_id = 10000 + offset
        persona = PERSONAS[offset % len(PERSONAS)]
        test_episodes.append({"episode_id": ep_id, "persona": persona})

    test_path.write_text(json.dumps(test_episodes, indent=2), encoding="utf-8")
    return {
        "train_episodes": n_train,
        "train_transitions": n_transitions,
        "test_episodes": n_test,
        "action_counts": action_counts,
        "train_path": str(train_path),
        "test_path": str(test_path),
    }


if __name__ == "__main__":
    stats = generate_datasets()
    print(json.dumps(stats, indent=2))
