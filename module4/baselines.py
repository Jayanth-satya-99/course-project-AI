"""
Module 4E — Fixed & Heuristic Baselines for Head-to-Head RL Benchmarking.
1. AlwaysEscalateUncertainPolicy (Baseline 1)
2. ApproveIfDocsProvidedPolicy (Baseline 2)
3. MinimaxOnlyPolicy (Baseline 3)
4. TabularQLearningPolicy (Baseline 4)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from module4.schemas import RLAction, RLDecision, RL_ACTION_TO_PLANNER_GOAL


def _load_fraud_thresholds() -> tuple[float, float]:
    p_path = Path(__file__).resolve().parent.parent / "policies.json"
    if not p_path.exists():
        return 0.70, 0.35
    gt = json.loads(p_path.read_text(encoding="utf-8")).get("global_thresholds", {})
    return (
        float(gt.get("fraud_auto_block_threshold", 0.70)),
        float(gt.get("fraud_escalation_min_threshold", 0.35)),
    )


class BaseRLPolicy:
    name: str = "BasePolicy"

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        raise NotImplementedError


class AlwaysEscalateUncertainPolicy(BaseRLPolicy):
    """Baseline 1: Escalates whenever any uncertainty/manipulation/mid-fraud exists."""

    name = "AlwaysEscalateUncertain"

    def __init__(self):
        self.fraud_block, self.fraud_esc_min = _load_fraud_thresholds()

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        hard_viol = state_vec[3] > 0.5
        uncertain = state_vec[5] > 0.0
        manip = state_vec[6] > 0.5
        fraud_p = state_vec[7]

        if hard_viol or fraud_p >= self.fraud_block:
            act = RLAction.REJECT if legal_mask[RLAction.REJECT] else RLAction.ESCALATE
        elif uncertain or manip or fraud_p >= self.fraud_esc_min:
            act = RLAction.ESCALATE
        elif legal_mask[RLAction.APPROVE]:
            act = RLAction.APPROVE
        else:
            act = RLAction.ESCALATE

        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
        )


class ApproveIfDocsProvidedPolicy(BaseRLPolicy):
    """
    Baseline 2: Naively approves whenever required docs are submitted
    (evaluated unmasked to demonstrate policy leakage under forged/manipulated docs
    or skipped return pickup/QC).
    """

    name = "ApproveIfDocsProvided"

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        is_missing = state_vec[10] > 0.5  # one-hot index 10 = 'missing'
        act = RLAction.ASK_EVIDENCE if is_missing else RLAction.APPROVE
        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
        )


class MinimaxOnlyPolicy(BaseRLPolicy):
    """Baseline 3: Maps Module 1's Minimax recommended action directly."""

    name = "MinimaxOnly"

    MINIMAX_TO_RL = {
        "APPROVE": RLAction.APPROVE,
        "REJECT": RLAction.REJECT,
        "REQUEST_EVIDENCE": RLAction.ASK_EVIDENCE,
        "RUN_VERIFICATION": RLAction.VERIFY_FURTHER,
        "ASK_CLARIFICATION": RLAction.VERIFY_FURTHER,
        "OFFER_ALTERNATIVE": RLAction.OFFER_ALTERNATIVE,
        "ESCALATE_MANAGER": RLAction.ESCALATE,
    }

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        rec = (context or {}).get("minimax_recommended_action", "ESCALATE_MANAGER")
        act = self.MINIMAX_TO_RL.get(rec, RLAction.ESCALATE)
        if legal_mask[int(act)] == 0:
            act = RLAction.ESCALATE
        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
        )


class TabularQLearningPolicy(BaseRLPolicy):
    """Classic Tabular Q-Learning actually trained via masked Bellman updates on offline_train.jsonl."""

    name = "TabularQLearning"

    def __init__(
        self,
        train_path: str | None = None,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epochs: int = 25,
    ):
        from pathlib import Path
        import json

        self.alpha = alpha
        self.gamma = gamma
        self.q_table: Dict[tuple, List[float]] = {}
        self.visit_counts: Dict[tuple, List[int]] = {}

        root = Path(__file__).resolve().parent.parent
        t_path = Path(train_path) if train_path else (root / "data" / "offline_train.jsonl")
        if t_path.exists():
            transitions = [
                json.loads(line)
                for line in t_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.fit(transitions, epochs=epochs)

    @staticmethod
    def _discretize(state_vec: List[float]) -> tuple:
        amount_tier = 0 if state_vec[1] <= 0.10 else (1 if state_vec[1] <= 0.50 else 2)
        hard_viol = 1 if state_vec[3] > 0.5 else 0
        uncertain = 1 if state_vec[5] > 0.0 else 0
        manip = 1 if state_vec[6] > 0.5 else 0
        fraud_bucket = 0 if state_vec[7] < 0.35 else (1 if state_vec[7] < 0.70 else 2)
        missing_doc = 1 if state_vec[10] > 0.5 else 0
        return (amount_tier, hard_viol, uncertain, manip, fraud_bucket, missing_doc)

    def fit(self, transitions: List[Dict[str, Any]], epochs: int = 25) -> None:
        for _ in range(epochs):
            for tr in transitions:
                s_key = self._discretize(tr["state"])
                ns_key = self._discretize(tr["next_state"])
                a = int(tr["action"])
                r = float(tr["reward"])
                done = bool(tr["done"])

                q_s = self.q_table.setdefault(s_key, [0.0] * 6)
                counts = self.visit_counts.setdefault(s_key, [0] * 6)
                counts[a] += 1

                if done:
                    target = r
                else:
                    q_next = self.q_table.get(ns_key, [0.0] * 6)
                    nmask = tr["next_legal_mask"]
                    legal_next = [q_next[k] for k in range(6) if nmask[k] == 1]
                    max_next = max(legal_next) if legal_next else 0.0
                    target = r + self.gamma * max_next

                q_s[a] += self.alpha * (target - q_s[a])

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        key = self._discretize(state_vec)
        q_vals = self.q_table.get(key)

        # If state was never seen in training, fall back to Module 1 Minimax instead of arbitrary ties
        if q_vals is None:
            return MinimaxOnlyPolicy().select_action(state_vec, legal_mask, context)

        best_idx = max(range(6), key=lambda k: q_vals[k] if legal_mask[k] == 1 else -1e9)
        act = RLAction(best_idx)
        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
        )
