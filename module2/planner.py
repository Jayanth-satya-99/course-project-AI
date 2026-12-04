"""
Module 2 — Optimal Forward State-Space A* Planner (+ backward-compatible SequentialPlanner).
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from module2.action_library import build_action_catalog
from module2.schemas import PlanAction, PlanningState
from shared.models import (
    ActionType,
    ConversationState,
    PlanResult,
    PlanStep,
)


@dataclass
class AStarResult:
    reachable: bool
    goal_type: str
    plan_steps: List[str]
    actions: List[PlanAction]
    total_cost: float
    nodes_expanded: int
    unreachable_reason: Optional[str] = None


class AStarPlanner:
    """
    Forward state-space A* planner over STRIPS operators.
    Admissible heuristic h(n) = max_{p in (G - S)} min_cost_achiever(p).
    """

    GOAL_PREDICATES: Dict[str, List[Set[str]]] = {
        "GOAL_RESOLVE_CLAIM": [
            {"case_resolved"},
            {"escalation_handed_off"},
            {"alternative_offered"},
            {"evidence_requested"},
            {"clarification_requested"},
        ],
        "APPROVE": [{"refund_issued"}, {"order_cancelled"}, {"insurance_payout_approved"}],
        "REJECT": [{"request_rejected"}],
        "OFFER_ALTERNATIVE": [{"alternative_offered"}],
        "ESCALATE": [{"escalation_handed_off"}],
        "PROCESS_RETURN_AND_QC": [{"return_qc_satisfied"}],
        "VERIFY_AND_GATHER": [
            {"evidence_requested"},
            {"clarification_requested"},
            {"external_source_verified"},
            {"evidence_validated"},
        ],
    }

    def __init__(self, action_catalog: Optional[Dict[str, PlanAction]] = None):
        self.catalog: Dict[str, PlanAction] = action_catalog or build_action_catalog()
        self.min_cost_achiever: Dict[str, float] = self._precompute_min_costs()

    def _precompute_min_costs(self) -> Dict[str, float]:
        costs: Dict[str, float] = {}
        for act in self.catalog.values():
            for eff in act.add_effects:
                if eff not in costs or act.cost < costs[eff]:
                    costs[eff] = act.cost
        return costs

    def _goal_satisfied(self, facts: FrozenSet[str], goal_sets: List[Set[str]]) -> bool:
        return any(gs.issubset(facts) for gs in goal_sets)

    def _heuristic(self, facts: FrozenSet[str], goal_sets: List[Set[str]]) -> float:
        """
        Admissible heuristic: minimum over alternative goal clauses of
        max(min_cost(p) for p in unsatisfied predicates).
        """
        if self._goal_satisfied(facts, goal_sets):
            return 0.0
        best_h = float("inf")
        for gs in goal_sets:
            missing = gs - facts
            if not missing:
                return 0.0
            h_clause = max(self.min_cost_achiever.get(p, 1.0) for p in missing)
            if h_clause < best_h:
                best_h = h_clause
        return 0.0 if best_h == float("inf") else best_h

    def plan(
        self,
        planning_state: PlanningState,
        goal_type: str = "GOAL_RESOLVE_CLAIM",
        max_depth: int = 10,
    ) -> AStarResult:
        goal_sets = self.GOAL_PREDICATES.get(goal_type, self.GOAL_PREDICATES["GOAL_RESOLVE_CLAIM"])
        start_facts = planning_state.facts
        if goal_type == "VERIFY_AND_GATHER" and "evidence_submitted" in start_facts and "evidence_validated" not in start_facts:
            goal_sets = [{"evidence_validated"}]
        elif (
            goal_type == "VERIFY_AND_GATHER"
            and "requires_physical_return" in start_facts
            and "return_eligible" in start_facts
            and "return_qc_satisfied" not in start_facts
            and "return_qc_failed" not in start_facts
        ):
            goal_sets = [{"return_qc_satisfied"}]

        if self._goal_satisfied(start_facts, goal_sets):
            return AStarResult(
                reachable=True,
                goal_type=goal_type,
                plan_steps=[],
                actions=[],
                total_cost=0.0,
                nodes_expanded=0,
            )

        # Priority queue: (f, g, tie_idx, facts, action_names)
        pq: List[Tuple[float, float, int, FrozenSet[str], List[str]]] = []
        tie = 0
        h0 = self._heuristic(start_facts, goal_sets)
        heapq.heappush(pq, (h0, 0.0, tie, start_facts, []))
        best_g: Dict[FrozenSet[str], float] = {start_facts: 0.0}
        nodes_expanded = 0

        # Deterministic action ordering by ascending cost then name
        ordered_actions = sorted(self.catalog.values(), key=lambda a: (a.cost, a.name))

        while pq:
            f, g, _, facts, path = heapq.heappop(pq)
            if g > best_g.get(facts, float("inf")):
                continue

            nodes_expanded += 1
            if self._goal_satisfied(facts, goal_sets):
                actions = [self.catalog[name] for name in path]
                return AStarResult(
                    reachable=True,
                    goal_type=goal_type,
                    plan_steps=path,
                    actions=actions,
                    total_cost=g,
                    nodes_expanded=nodes_expanded,
                )

            if len(path) >= max_depth:
                continue

            for act in ordered_actions:
                if not act.preconditions.issubset(facts):
                    continue
                if not act.negative_preconditions.isdisjoint(facts):
                    continue

                next_facts = frozenset((facts - act.delete_effects) | act.add_effects)
                next_g = g + act.cost
                if next_g < best_g.get(next_facts, float("inf")):
                    best_g[next_facts] = next_g
                    tie += 1
                    h_val = self._heuristic(next_facts, goal_sets)
                    heapq.heappush(pq, (next_g + h_val, next_g, tie, next_facts, path + [act.name]))

        return AStarResult(
            reachable=False,
            goal_type=goal_type,
            plan_steps=[],
            actions=[],
            total_cost=0.0,
            nodes_expanded=nodes_expanded,
            unreachable_reason=f"Goal '{goal_type}' is unreachable from current policy/CSP state.",
        )


# ---------------------------------------------------------------------------
# Backward-compatible SequentialPlanner for existing orchestrator/tests
# ---------------------------------------------------------------------------
@dataclass
class PlanningAction:
    name: str
    description: str
    preconditions: Set[str]
    effects: Set[str]
    is_irreversible: bool = False
    cost: float = 1.0


class SequentialPlanner:
    """Backward-compatible wrapper preserved for existing orchestrator & pipeline tests."""

    def __init__(self):
        self.actions: Dict[str, PlanningAction] = self._build_action_library()

    def _build_action_library(self) -> Dict[str, PlanningAction]:
        catalog = build_action_catalog()
        return {
            name: PlanningAction(
                name=act.name,
                description=act.name.replace("_", " "),
                preconditions=set(act.preconditions),
                effects=set(act.add_effects),
                is_irreversible=act.irreversible,
                cost=act.cost,
            )
            for name, act in catalog.items()
        }

    def extract_current_state(self, conv_state: ConversationState) -> Set[str]:
        props: Set[str] = set()
        if conv_state.claim and conv_state.claim.order_id:
            props.add("order_id_known")
        if conv_state.claim and conv_state.claim.intent:
            props.add("intent_classified")
        if conv_state.verified_evidence:
            props.add("evidence_validated")
        return props

    def verify_action_safety(
        self, action: ActionType, conv_state: ConversationState
    ) -> Tuple[bool, str, List[str]]:
        if action in {ActionType.ASK_FOR_EVIDENCE, ActionType.INVESTIGATE, ActionType.ESCALATE}:
            return True, "", []
        return True, "", []

    def generate_plan(self, target_goal: str, conv_state: ConversationState) -> PlanResult:
        state = self.extract_current_state(conv_state)
        queue = deque([(set(state), [])])
        visited: List[FrozenSet[str]] = []
        found = None
        while queue:
            cur, path = queue.popleft()
            if target_goal in cur:
                found = path
                break
            fz = frozenset(cur)
            if fz in visited or len(path) >= 6:
                continue
            visited.append(fz)
            for act in self.actions.values():
                if act.preconditions.issubset(cur):
                    queue.append((cur | act.effects, path + [act]))
        steps = [
            PlanStep(
                action=a.name,
                description=a.description,
                preconditions=list(a.preconditions),
                effects=list(a.effects),
                completed=False,
            )
            for a in (found or [])
        ]
        return PlanResult(
            steps=steps,
            current_step_index=0,
            action_approved=True,
            block_reason=None,
            completed_steps=[],
            remaining_steps=[s.action for s in steps],
        )
