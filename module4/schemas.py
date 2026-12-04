"""
Module 4 Schemas — RLAction, OfflineTransition, RLDecision, BenchmarkMetrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dc_fields
from enum import IntEnum
from typing import Any, Dict, List


class RLAction(IntEnum):
    APPROVE = 0
    REJECT = 1
    ASK_EVIDENCE = 2
    VERIFY_FURTHER = 3
    OFFER_ALTERNATIVE = 4
    ESCALATE = 5


RL_ACTION_TO_PLANNER_GOAL: Dict[RLAction, str] = {
    RLAction.APPROVE: "APPROVE",
    RLAction.REJECT: "REJECT",
    RLAction.ASK_EVIDENCE: "VERIFY_AND_GATHER",
    RLAction.VERIFY_FURTHER: "VERIFY_AND_GATHER",
    RLAction.OFFER_ALTERNATIVE: "OFFER_ALTERNATIVE",
    RLAction.ESCALATE: "ESCALATE",
}


def LEGAL_MASK_FROM_MODULE1(legal_actions_mask: List[str]) -> List[int]:
    """Convert Module 1's string legal_actions_mask into a 6-element binary mask [0|1]*6."""
    allowed = set(legal_actions_mask)
    return [
        1 if "APPROVE" in allowed else 0,
        1 if "REJECT" in allowed else 0,
        1 if ("REQUEST_EVIDENCE" in allowed or "ASK_CLARIFICATION" in allowed) else 0,
        1 if ("RUN_VERIFICATION" in allowed or "ASK_CLARIFICATION" in allowed) else 0,
        1 if "OFFER_ALTERNATIVE" in allowed else 0,
        1 if "ESCALATE_MANAGER" in allowed else 0,
    ]


class _BaseSchema:
    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]):
        valid = {f.name for f in dc_fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class OfflineTransition(_BaseSchema):
    episode_id: int
    turn_id: int
    persona: str
    state: List[float]
    action: int
    reward: float
    next_state: List[float]
    done: bool
    legal_mask: List[int]
    next_legal_mask: List[int]
    behavior_prob: float
    behavior_policy: str


@dataclass
class RLDecision(_BaseSchema):
    chosen_action: RLAction
    action_name: str
    q_values: Dict[str, float] = field(default_factory=dict)
    masked_q_values: Dict[str, float] = field(default_factory=dict)
    legal_mask: List[int] = field(default_factory=lambda: [1, 1, 1, 1, 1, 1])
    policy_name: str = "DiscreteCQL"
    planner_goal: str = "GOAL_RESOLVE_CLAIM"
    behavior_prob: float = 1.0


@dataclass
class BenchmarkMetrics(_BaseSchema):
    policy_name: str
    episodes: int
    mean_reward: float
    policy_compliance_rate: float
    fraud_precision: float
    fraud_recall: float
    fraud_f1: float
    false_rejection_rate: float
    net_financial_cost_inr: float
    avg_verification_actions: float
    escalation_frequency: float
    robustness_by_persuasion: Dict[str, float] = field(default_factory=dict)
