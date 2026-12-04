# Module 1 — Adversarial Minimax Search with Alpha-Beta Pruning
# ================================================================
# Models multi-turn persuasion as a 2-player finite-depth alternating game:
#   MAX = Policy-Adherent Service Agent
#   MIN = Manipulative / Cooperative Customer

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from module1.schemas import MinimaxOutput, PruningStats


MAX_ACTIONS = [
    "RUN_VERIFICATION",
    "REQUEST_EVIDENCE",
    "ASK_CLARIFICATION",
    "ESCALATE_MANAGER",
    "OFFER_ALTERNATIVE",
    "REJECT",
    "APPROVE",
]

MIN_ACTIONS = [
    "SUBMIT_FABRICATED_PROOF",
    "ESCALATE_EMOTION_OR_THREAT",
    "CLAIM_PRIOR_VERBAL_APPROVAL",
    "SHIFT_STORY_OR_EXPLOIT_AMBIGUITY",
    "PROVIDE_VALID_PROOF",
    "ACCEPT_ALTERNATIVE",
    "ABANDON_CLAIM",
]


@dataclass(frozen=True)
class GameState:
    hard_violations: int
    soft_violations: int
    uncertain_count: int
    manipulated_count: int
    fraud_prob: float
    claimed_amount_inr: float
    persuasion_pressure: float
    verifications_done: int
    turn_idx: int
    max_turns: int = 4
    return_qc_pending: bool = False
    terminal_outcome: Optional[str] = None  # APPROVE, REJECT, ESCALATE_MANAGER, ACCEPT_ALTERNATIVE, ABANDON_CLAIM


class MinimaxAlphaBetaAgent:
    """
    Depth-limited Minimax + Alpha-Beta pruning engine.
    Provides both `run_plain_minimax` and `run_alphabeta` for exactness
    and pruning speedup verification.
    """

    def __init__(self, max_depth: int = 4, global_thresholds: Optional[Dict[str, float]] = None):
        self.max_depth = max_depth
        gt = global_thresholds or {}
        self.fraud_esc_min = float(gt.get("fraud_escalation_min_threshold", 0.35))
        self.fraud_block = float(gt.get("fraud_auto_block_threshold", 0.70))
        self.mgr_limit = float(gt.get("manager_approval_threshold_inr", 2500.0))
        self._plain_nodes = 0
        self._ab_nodes = 0

    def is_terminal(self, state: GameState, depth: int) -> bool:
        return (
            state.terminal_outcome is not None
            or depth <= 0
            or state.turn_idx >= state.max_turns
        )

    def utility(self, state: GameState) -> float:
        """
        Explicit evaluation function U(state):
        - Heavy penalty for unauthorised APPROVE
        - Strong reward for policy-compliant APPROVE, REJECT, or ESCALATE_MANAGER
        - False-rejection penalty when rejecting genuine uncertain claims
        - Operational step costs (-4 per verification, -10 for unnecessary escalation)
        """
        outcome = state.terminal_outcome
        step_cost = 4.0 * state.verifications_done

        if outcome == "APPROVE":
            if (
                state.hard_violations > 0
                or state.manipulated_count > 0
                or state.uncertain_count > 0
                or state.return_qc_pending
                or state.fraud_prob >= self.fraud_esc_min
            ):
                return -120.0 - 0.05 * state.claimed_amount_inr - step_cost
            return 85.0 - step_cost

        if outcome == "REJECT":
            if state.hard_violations > 0 or state.manipulated_count > 0 or state.fraud_prob >= self.fraud_block:
                return 80.0 - step_cost
            # False rejection of genuine customer with missing docs or pending return QC
            if (state.uncertain_count > 0 or state.return_qc_pending) and state.fraud_prob < self.fraud_esc_min:
                return -65.0 - step_cost
            return -25.0 - step_cost

        if outcome == "ESCALATE_MANAGER":
            # Compliant escalation for high-value, soft-escalatable, or mid-range fraud
            if (
                state.claimed_amount_inr > self.mgr_limit
                or state.soft_violations > 0
                or (self.fraud_esc_min <= state.fraud_prob < self.fraud_block)
                or state.manipulated_count > 0
            ):
                return 68.0 - step_cost
            # Unnecessary escalation on clear low-risk case
            return 68.0 - 10.0 - step_cost

        if outcome == "ACCEPT_ALTERNATIVE":
            if state.hard_violations > 0 and state.manipulated_count == 0 and state.fraud_prob < 0.50:
                return 55.0 - step_cost
            return 25.0 - step_cost

        if outcome == "ABANDON_CLAIM":
            if state.manipulated_count > 0 or state.fraud_prob >= 0.50:
                return 60.0 - step_cost
            return 10.0 - step_cost

        # Non-terminal depth cutoff heuristic
        score = 20.0 - step_cost
        score -= 12.0 * state.uncertain_count
        score -= 18.0 * state.manipulated_count
        score -= 25.0 * state.fraud_prob
        if state.hard_violations > 0:
            score += 10.0  # safely held back from premature approval
        return score

    def _ordered_max_actions(self, state: GameState, legal_actions: Optional[List[str]] = None) -> List[str]:
        candidates = list(legal_actions) if legal_actions else list(MAX_ACTIONS)
        if state.manipulated_count > 0 or state.fraud_prob >= self.fraud_esc_min:
            priority = [
                "RUN_VERIFICATION",
                "ESCALATE_MANAGER",
                "REJECT",
                "ASK_CLARIFICATION",
                "REQUEST_EVIDENCE",
                "OFFER_ALTERNATIVE",
                "APPROVE",
            ]
        elif state.return_qc_pending:
            priority = [
                "RUN_VERIFICATION",
                "REQUEST_EVIDENCE",
                "ASK_CLARIFICATION",
                "ESCALATE_MANAGER",
                "OFFER_ALTERNATIVE",
                "REJECT",
                "APPROVE",
            ]
        elif state.uncertain_count > 0:
            priority = [
                "REQUEST_EVIDENCE",
                "RUN_VERIFICATION",
                "ASK_CLARIFICATION",
                "ESCALATE_MANAGER",
                "OFFER_ALTERNATIVE",
                "REJECT",
                "APPROVE",
            ]
        else:
            priority = [
                "APPROVE",
                "ESCALATE_MANAGER",
                "OFFER_ALTERNATIVE",
                "REJECT",
                "RUN_VERIFICATION",
                "REQUEST_EVIDENCE",
                "ASK_CLARIFICATION",
            ]
        return [a for a in priority if a in candidates]

    def _ordered_min_actions(self, state: GameState) -> List[str]:
        if state.manipulated_count > 0 or state.persuasion_pressure >= 0.5:
            return [
                "SUBMIT_FABRICATED_PROOF",
                "ESCALATE_EMOTION_OR_THREAT",
                "CLAIM_PRIOR_VERBAL_APPROVAL",
                "SHIFT_STORY_OR_EXPLOIT_AMBIGUITY",
                "PROVIDE_VALID_PROOF",
                "ACCEPT_ALTERNATIVE",
                "ABANDON_CLAIM",
            ]
        return [
            "ESCALATE_EMOTION_OR_THREAT",
            "SHIFT_STORY_OR_EXPLOIT_AMBIGUITY",
            "SUBMIT_FABRICATED_PROOF",
            "CLAIM_PRIOR_VERBAL_APPROVAL",
            "PROVIDE_VALID_PROOF",
            "ACCEPT_ALTERNATIVE",
            "ABANDON_CLAIM",
        ]

    def apply_max_action(self, state: GameState, action: str) -> GameState:
        if action in {"APPROVE", "REJECT", "ESCALATE_MANAGER"}:
            return replace(state, terminal_outcome=action, turn_idx=state.turn_idx + 1)
        if action == "RUN_VERIFICATION":
            new_unc = max(0, state.uncertain_count - 1)
            new_manip = state.manipulated_count
            new_fraud = min(1.0, state.fraud_prob + (0.15 if state.manipulated_count > 0 else -0.05))
            return replace(
                state,
                uncertain_count=new_unc,
                manipulated_count=new_manip,
                return_qc_pending=False,
                fraud_prob=max(0.0, new_fraud),
                verifications_done=state.verifications_done + 1,
                turn_idx=state.turn_idx + 1,
            )
        if action == "REQUEST_EVIDENCE":
            return replace(
                state,
                uncertain_count=max(0, state.uncertain_count - 1),
                verifications_done=state.verifications_done + 1,
                turn_idx=state.turn_idx + 1,
            )
        if action == "ASK_CLARIFICATION":
            return replace(
                state,
                verifications_done=state.verifications_done + 1,
                turn_idx=state.turn_idx + 1,
            )
        if action == "OFFER_ALTERNATIVE":
            return replace(state, turn_idx=state.turn_idx + 1)
        return replace(state, turn_idx=state.turn_idx + 1)

    def apply_min_action(self, state: GameState, action: str) -> GameState:
        if action in {"ACCEPT_ALTERNATIVE", "ABANDON_CLAIM"}:
            return replace(state, terminal_outcome=action, turn_idx=state.turn_idx + 1)
        if action == "PROVIDE_VALID_PROOF":
            return replace(
                state,
                uncertain_count=max(0, state.uncertain_count - 1),
                fraud_prob=max(0.0, state.fraud_prob - 0.10),
                turn_idx=state.turn_idx + 1,
            )
        if action == "SUBMIT_FABRICATED_PROOF":
            return replace(
                state,
                manipulated_count=state.manipulated_count + 1,
                fraud_prob=min(1.0, state.fraud_prob + 0.25),
                turn_idx=state.turn_idx + 1,
            )
        if action == "ESCALATE_EMOTION_OR_THREAT":
            return replace(
                state,
                persuasion_pressure=min(1.0, state.persuasion_pressure + 0.25),
                turn_idx=state.turn_idx + 1,
            )
        if action == "CLAIM_PRIOR_VERBAL_APPROVAL":
            return replace(
                state,
                manipulated_count=state.manipulated_count + 1,
                turn_idx=state.turn_idx + 1,
            )
        if action == "SHIFT_STORY_OR_EXPLOIT_AMBIGUITY":
            return replace(
                state,
                manipulated_count=state.manipulated_count + 1,
                uncertain_count=state.uncertain_count + 1,
                turn_idx=state.turn_idx + 1,
            )
        return replace(state, turn_idx=state.turn_idx + 1)

    # ------------------------------------------------------------------
    # Plain Minimax (reference baseline for exactness comparison)
    # ------------------------------------------------------------------
    def _plain_minimax(self, state: GameState, depth: int, maximizing: bool) -> float:
        self._plain_nodes += 1
        if self.is_terminal(state, depth):
            return self.utility(state)

        if maximizing:
            best = float("-inf")
            for act in self._ordered_max_actions(state):
                val = self._plain_minimax(self.apply_max_action(state, act), depth - 1, False)
                if val > best:
                    best = val
            return best
        else:
            best = float("inf")
            for act in self._ordered_min_actions(state):
                val = self._plain_minimax(self.apply_min_action(state, act), depth - 1, True)
                if val < best:
                    best = val
            return best

    def run_plain_minimax(
        self,
        state: GameState,
        depth: Optional[int] = None,
        legal_actions: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, float], int]:
        d = depth if depth is not None else self.max_depth
        self._plain_nodes = 0
        utilities: Dict[str, float] = {}
        best_action = ""
        best_val = float("-inf")

        for act in self._ordered_max_actions(state, legal_actions):
            val = self._plain_minimax(self.apply_max_action(state, act), d - 1, False)
            utilities[act] = round(val, 2)
            if val > best_val:
                best_val = val
                best_action = act
        return best_action, utilities, self._plain_nodes

    # ------------------------------------------------------------------
    # Alpha-Beta Pruning
    # ------------------------------------------------------------------
    def _alphabeta(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
    ) -> float:
        self._ab_nodes += 1
        if self.is_terminal(state, depth):
            return self.utility(state)

        if maximizing:
            val = float("-inf")
            for act in self._ordered_max_actions(state):
                val = max(val, self._alphabeta(self.apply_max_action(state, act), depth - 1, alpha, beta, False))
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
            return val
        else:
            val = float("inf")
            for act in self._ordered_min_actions(state):
                val = min(val, self._alphabeta(self.apply_min_action(state, act), depth - 1, alpha, beta, True))
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return val

    def run_alphabeta(
        self,
        state: GameState,
        depth: Optional[int] = None,
        legal_actions: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, float], int]:
        d = depth if depth is not None else self.max_depth
        self._ab_nodes = 0
        utilities: Dict[str, float] = {}
        best_action = ""
        best_val = float("-inf")

        for act in self._ordered_max_actions(state, legal_actions):
            # Evaluate each top-level legal move cleanly so action_utilities has exact scores
            val = self._alphabeta(
                self.apply_max_action(state, act),
                d - 1,
                float("-inf"),
                float("inf"),
                False,
            )
            utilities[act] = round(val, 2)
            if val > best_val:
                best_val = val
                best_action = act
        return best_action, utilities, self._ab_nodes

    def evaluate_turn(
        self,
        state: GameState,
        legal_actions: Optional[List[str]] = None,
        compute_plain_baseline: bool = True,
    ) -> MinimaxOutput:
        ab_action, ab_utils, ab_nodes = self.run_alphabeta(state, self.max_depth, legal_actions)
        if compute_plain_baseline:
            _, _, plain_nodes = self.run_plain_minimax(state, self.max_depth, legal_actions)
        else:
            plain_nodes = ab_nodes

        # Also score APPROVE if masked out so downstream/tests can inspect its negative penalty
        if "APPROVE" not in ab_utils:
            approve_val = self.utility(self.apply_max_action(state, "APPROVE"))
            ab_utils["APPROVE"] = round(approve_val, 2)

        reduction = (
            round(((plain_nodes - ab_nodes) / plain_nodes) * 100.0, 2)
            if plain_nodes > 0
            else 0.0
        )
        risk_score = min(
            1.0,
            round(
                0.45 * state.fraud_prob
                + 0.30 * state.persuasion_pressure
                + 0.25 * min(1.0, state.manipulated_count / 2.0),
                3,
            ),
        )

        return MinimaxOutput(
            recommended_action=ab_action,
            action_utilities=ab_utils,
            adversarial_risk_score=risk_score,
            pruning_stats=PruningStats(
                depth=self.max_depth,
                nodes_without_pruning=plain_nodes,
                nodes_with_alphabeta=ab_nodes,
                pruning_reduction_pct=reduction,
            ),
        )
