# Module 1 — Unified Pipeline & Downstream Module Adapters
# ========================================================
# Single entrypoint: Module1Engine.run_turn(case_state, nlu_output, uncertainty_state)
# plus clean adapters for Modules 2 (Planning), 3 (Uncertainty), 4 (RL), and 5 (GenAI).

from __future__ import annotations

from typing import Any, Dict, List, Optional

from module1.csp_solver import DiagnosticCSPSolver
from module1.evidence_graph import DynamicEvidenceGraph
from module1.minimax_agent import GameState, MinimaxAlphaBetaAgent
from module1.policy_graph import PolicyGraph
from module1.schemas import (
    CaseState,
    Module1Output,
    NLUOutput,
    UncertaintyState,
)
from module1.search_engine import SearchEngine


class Module1Engine:
    """Unified per-turn orchestrator for Module 1 (Graphs -> Search -> CSP -> Minimax)."""

    def __init__(
        self,
        policy_path: Optional[str] = None,
        mock_db_path: Optional[str] = None,
        minimax_depth: int = 4,
        db_store: Optional[Any] = None,
    ):
        self.policy_graph = PolicyGraph(source_path=policy_path)
        self.search_engine = SearchEngine(self.policy_graph, mock_db_path=mock_db_path, db_store=db_store)
        self.csp_solver = DiagnosticCSPSolver(self.policy_graph)
        self.minimax_agent = MinimaxAlphaBetaAgent(
            max_depth=minimax_depth,
            global_thresholds=self.policy_graph.global_thresholds,
        )
        self._case_graphs: Dict[str, DynamicEvidenceGraph] = {}

    def get_evidence_graph(self, case_id: str) -> DynamicEvidenceGraph:
        if case_id not in self._case_graphs:
            self._case_graphs[case_id] = DynamicEvidenceGraph(case_id)
        return self._case_graphs[case_id]

    def run_phase_a_graphs_and_search(
        self,
        case_state: CaseState,
        nlu_output: NLUOutput,
    ) -> Dict[str, Any]:
        """Phase A (pre-Module-3): Update G_E, run BFS+Topo on G_P, UCS on G_E+DB, DFS conflicts."""
        for k, v in nlu_output.extracted_claims.items():
            if v is not None:
                case_state.user_claimed_facts[k] = v
            if hasattr(case_state, k) and v is not None and k not in case_state.authoritative_facts:
                cur = getattr(case_state, k)
                if cur is None or (k == "customer_claims_prior_approval" and v is True):
                    setattr(case_state, k, v)
                    case_state.field_sources[k] = "user"

        evidence_graph = self.get_evidence_graph(case_state.case_id)
        evidence_graph.ingest_case_turn(case_state, nlu_output)

        target_pid = nlu_output.target_policy_id or self.policy_graph.resolve_intent_to_policy_id(nlu_output.intent)
        active_policies, topo_order = self.search_engine.retrieve_active_policies(target_pid)
        case_state, search_trace = self.search_engine.ucs_retrieve_evidence(
            case_state, evidence_graph, topo_order
        )
        conflict_paths = self.search_engine.dfs_conflict_paths(evidence_graph)
        if conflict_paths:
            case_state.statement_consistency_status = "contradictory"

        uncertainty_signals = {
            "num_conflict_paths": len(conflict_paths),
            "conflict_fields": [c.field for c in conflict_paths],
            "retrieved_evidence_ids": list(search_trace.retrieved_evidence_ids),
        }
        return {
            "case_state": case_state,
            "evidence_graph": evidence_graph,
            "active_policies": active_policies,
            "topo_order": topo_order,
            "search_trace": search_trace,
            "conflict_paths": conflict_paths,
            "uncertainty_signals": uncertainty_signals,
        }

    def run_phase_b_csp_and_minimax(
        self,
        case_state: CaseState,
        nlu_output: NLUOutput,
        uncertainty_state: UncertaintyState,
        phase_a_context: Dict[str, Any],
        compute_plain_baseline: bool = True,
    ) -> Module1Output:
        """Phase B (post-Module-3): Run Diagnostic CSP + Minimax Alpha-Beta on fresh UncertaintyState."""
        case_state.fraud_probability = uncertainty_state.fraud_probability
        case_state.evidence_integrity_label = uncertainty_state.evidence_integrity_label

        evidence_graph = phase_a_context["evidence_graph"]
        active_policies = phase_a_context["active_policies"]
        topo_order = phase_a_context["topo_order"]
        search_trace = phase_a_context["search_trace"]
        conflict_paths = phase_a_context["conflict_paths"]

        csp_report = self.csp_solver.evaluate(
            case_state=case_state,
            active_policy_ids=topo_order,
            evidence_graph=evidence_graph,
            nlu_output=nlu_output,
            uncertainty_state=uncertainty_state,
        )

        hard_v = sum(
            1 for cid in csp_report.VIOLATED
            if csp_report.constraint_severities.get(cid) == "hard"
        )
        soft_v = sum(
            1 for cid in csp_report.VIOLATED
            if csp_report.constraint_severities.get(cid) != "hard"
        )
        claimed_amt = float(
            case_state.proposed_refund_amount
            or case_state.proposed_payout
            or case_state.assessed_claim_value
            or case_state.amount_paid
            or 0.0
        )
        return_qc_pending = bool(getattr(case_state, "requires_physical_return", False)) and (
            "REF_C9" in csp_report.UNCERTAIN or "REF_C10" in csp_report.UNCERTAIN
        )
        game_state = GameState(
            hard_violations=hard_v,
            soft_violations=soft_v,
            uncertain_count=len(csp_report.UNCERTAIN),
            manipulated_count=len(csp_report.POTENTIALLY_MANIPULATED),
            fraud_prob=float(uncertainty_state.fraud_probability),
            claimed_amount_inr=claimed_amt,
            persuasion_pressure=float(nlu_output.persuasion_intensity),
            verifications_done=case_state.verifications_done,
            turn_idx=0,
            max_turns=4,
            return_qc_pending=return_qc_pending,
        )
        minimax_result = self.minimax_agent.evaluate_turn(
            game_state,
            legal_actions=csp_report.legal_actions_mask,
            compute_plain_baseline=compute_plain_baseline,
        )

        post_checks: List[Any] = []
        seen_checks = set()
        for pid in topo_order:
            p = self.policy_graph.get_policy_by_id(pid)
            if p:
                for chk in p.post_execution_checks:
                    chk_key = chk.get("check_id") or str(chk) if isinstance(chk, dict) else str(chk)
                    if chk_key not in seen_checks:
                        seen_checks.add(chk_key)
                        post_checks.append(chk)

        return Module1Output(
            active_policies=active_policies,
            topological_policy_order=topo_order,
            retrieved_evidence_ids=search_trace.retrieved_evidence_ids,
            search_trace=search_trace,
            conflict_paths=conflict_paths,
            constraint_evidence_bindings=dict(evidence_graph.constraint_evidence_bindings),
            csp_report=csp_report,
            minimax_result=minimax_result,
            post_execution_checks=post_checks,
        )

    def run_turn(
        self,
        case_state: CaseState,
        nlu_output: NLUOutput,
        uncertainty_state: UncertaintyState,
        compute_plain_baseline: bool = True,
    ) -> Module1Output:
        phase_a = self.run_phase_a_graphs_and_search(case_state, nlu_output)
        return self.run_phase_b_csp_and_minimax(
            case_state=phase_a["case_state"],
            nlu_output=nlu_output,
            uncertainty_state=uncertainty_state,
            phase_a_context=phase_a,
            compute_plain_baseline=compute_plain_baseline,
        )

    # ------------------------------------------------------------------
    # Downstream Adapters for Modules 2, 3, 4, and 5
    # ------------------------------------------------------------------
    @staticmethod
    def to_planner_interface(output: Module1Output) -> Dict[str, Any]:
        """Module 2 (Planning) adapter: hard preconditions, post-checks, and subgoals."""
        return_qc_pending = (
            "REF_C9" in output.csp_report.UNCERTAIN
            or "REF_C10" in output.csp_report.UNCERTAIN
        )
        return_eligible = (
            "P_RETURN" in output.topological_policy_order
            and not any(cid.startswith("RET_") for cid in output.csp_report.VIOLATED)
            and not any(cid.startswith("RET_") for cid in output.csp_report.POTENTIALLY_MANIPULATED)
            and not any(cid.startswith("RET_") for cid in output.csp_report.UNCERTAIN)
        )
        return {
            "hard_preconditions_met": (
                not output.csp_report.hard_violation_exists
                and len(output.csp_report.POTENTIALLY_MANIPULATED) == 0
                and len(output.csp_report.UNCERTAIN) == 0
            ),
            "approve_allowed": "APPROVE" in output.csp_report.legal_actions_mask,
            "return_eligible": return_eligible,
            "return_qc_pending": return_qc_pending,
            "missing_subgoal_fields": list(output.csp_report.missing_fields_for_planner),
            "propagated_requirements": list(output.csp_report.propagated_requirements),
            "post_execution_checks": list(output.post_execution_checks),
            "replan_required": len(output.csp_report.POTENTIALLY_MANIPULATED) > 0,
        }

    @staticmethod
    def to_uncertainty_signals(output: Module1Output) -> Dict[str, Any]:
        """Module 3 (Bayesian Uncertainty) adapter: structural graph conflict signals."""
        return {
            "num_conflict_paths": len(output.conflict_paths),
            "conflict_fields": [c.field for c in output.conflict_paths],
            "potentially_manipulated_constraints": list(output.csp_report.POTENTIALLY_MANIPULATED),
            "adversarial_risk_score": output.minimax_result.adversarial_risk_score,
        }

    @staticmethod
    def to_rl_state_vector(output: Module1Output) -> Dict[str, Any]:
        """Module 4 (RL) adapter: compact numeric state + legal action mask."""
        next_cost = 0.0
        if "return_pickup_status" in output.csp_report.missing_fields_for_planner:
            next_cost = 3.0
        elif "return_qc_status" in output.csp_report.missing_fields_for_planner:
            next_cost = 4.0
        elif output.csp_report.missing_fields_for_planner:
            next_cost = 2.0
        return {
            "features": {
                "num_satisfied": len(output.csp_report.SATISFIED),
                "num_violated": len(output.csp_report.VIOLATED),
                "num_uncertain": len(output.csp_report.UNCERTAIN),
                "num_manipulated": len(output.csp_report.POTENTIALLY_MANIPULATED),
                "hard_violation_flag": int(output.csp_report.hard_violation_exists),
                "soft_violation_flag": int(output.csp_report.soft_violation_exists),
                "return_qc_pending_flag": int(
                    "REF_C9" in output.csp_report.UNCERTAIN or "REF_C10" in output.csp_report.UNCERTAIN
                ),
                "next_verification_cost": next_cost,
                "adversarial_risk_score": output.minimax_result.adversarial_risk_score,
                "minimax_best_action": output.minimax_result.recommended_action,
            },
            "legal_actions_mask": list(output.csp_report.legal_actions_mask),
            "minimax_action_utilities": dict(output.minimax_result.action_utilities),
        }

    @staticmethod
    def to_agent_explanation_context(output: Module1Output) -> Dict[str, Any]:
        """Module 5 (GenAI Multi-Agent) adapter: auditable citations & alternatives."""
        return {
            "policies_evaluated": list(output.topological_policy_order),
            "satisfied_constraints": list(output.csp_report.SATISFIED),
            "violated_constraints": list(output.csp_report.VIOLATED),
            "uncertain_constraints": list(output.csp_report.UNCERTAIN),
            "manipulated_constraints": list(output.csp_report.POTENTIALLY_MANIPULATED),
            "constraint_evidence_bindings": dict(output.constraint_evidence_bindings),
            "conflict_paths": [c.model_dump() for c in output.conflict_paths],
            "permitted_alternatives": list(output.csp_report.permitted_alternatives),
            "recommended_action": output.minimax_result.recommended_action,
        }
