"""
Module 2 Schemas — PlanningState, PlanAction, ReplanTrigger, ExecutionResult, Module2Output.
Uses pure-stdlib dataclasses with Pydantic-v2-compatible model_dump/model_validate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dc_fields
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set


class ReplanTrigger(str, Enum):
    NEW_EVIDENCE_SUBMITTED = "NEW_EVIDENCE_SUBMITTED"
    CUSTOMER_ACCOUNT_CHANGED = "CUSTOMER_ACCOUNT_CHANGED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    ESCALATION_REQUIRED = "ESCALATION_REQUIRED"
    POST_CHECK_FAILED = "POST_CHECK_FAILED"


class _BaseSchema:
    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]):
        valid = {f.name for f in dc_fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class PlanningState(_BaseSchema):
    facts: FrozenSet[str] = field(default_factory=frozenset)
    missing_fields: List[str] = field(default_factory=list)
    active_policies: List[str] = field(default_factory=list)
    legal_actions_mask: List[str] = field(default_factory=list)
    fraud_probability: float = 0.0
    proposed_refund_amount: float = 0.0


@dataclass
class PlanAction(_BaseSchema):
    name: str
    category: str  # "internal" | "user_turn" | "external" | "manager" | "terminal"
    cost: float
    irreversible: bool
    interactive: bool
    preconditions: Set[str] = field(default_factory=set)
    negative_preconditions: Set[str] = field(default_factory=set)
    add_effects: Set[str] = field(default_factory=set)
    delete_effects: Set[str] = field(default_factory=set)
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplanEvent(_BaseSchema):
    turn_id: int
    trigger: ReplanTrigger
    reason: str
    old_plan_steps: List[str] = field(default_factory=list)
    new_plan_steps: List[str] = field(default_factory=list)
    blocked_actions: List[str] = field(default_factory=list)


@dataclass
class ExecutionResult(_BaseSchema):
    action_name: str
    executed: bool
    blocked_by_guard: bool = False
    block_reason: Optional[str] = None
    state_updates: Dict[str, Any] = field(default_factory=dict)
    post_checks_passed: bool = True
    failed_post_checks: List[str] = field(default_factory=list)


@dataclass
class Module2Output(_BaseSchema):
    goal_type: str
    planned_steps: List[str] = field(default_factory=list)
    executed_steps: List[ExecutionResult] = field(default_factory=list)
    next_interactive_action: Optional[PlanAction] = None
    plan_total_cost: float = 0.0
    nodes_expanded: int = 0
    replan_triggered: bool = False
    replan_history: List[ReplanEvent] = field(default_factory=list)
    guard_violations_prevented: List[str] = field(default_factory=list)
    is_terminal: bool = False
    reachable: bool = True
    unreachable_reason: Optional[str] = None
