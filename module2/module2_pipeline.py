"""
Module 2 — Unified Planning & Execution Pipeline (Module2Engine).
Bridges Module 1 -> AStarPlanner -> ExecutionGuard -> ToolExecutor -> DynamicReplanner,
with live post-tool re-entry support (including Return Pickup -> Warehouse QC -> Refund).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from module1.schemas import CaseState, Module1Output, UncertaintyState
from module2.action_library import build_action_catalog, build_planning_state
from module2.execution_guard import ExecutionGuard
from module2.executor import ToolExecutor
from module2.planner import AStarPlanner
from module2.replanner import DynamicReplanner
from module2.schemas import (
    ExecutionResult,
    Module2Output,
    PlanAction,
    ReplanEvent,
    ReplanTrigger,
)

PostToolCallback = Callable[
    [str, Dict[str, Any], CaseState, Module1Output, UncertaintyState],
    Tuple[Module1Output, UncertaintyState],
]


class Module2Engine:
    """Unified Sequential Planning & Dynamic Replanning orchestrator."""

    def __init__(
        self,
        policy_path: Optional[str] = None,
        mock_db_path: Optional[str] = None,
        db_store: Optional[Any] = None,
    ):
        self.catalog = build_action_catalog()
        self.planner = AStarPlanner(self.catalog)
        self.guard = ExecutionGuard(policy_path=policy_path)
        self.executor = ToolExecutor(mock_db_path=mock_db_path, db_store=db_store)
        self.replanner = DynamicReplanner()

    @staticmethod
    def _sync_standalone_qc_pass(
        case_state: CaseState,
        module1_output: Module1Output,
        uncertainty_state: UncertaintyState,
    ) -> None:
        """
        When Module2Engine runs standalone (without post_tool_callback from MasterOrchestrator),
        unlock REF_C3/REF_C9/REF_C10 once warehouse QC passes so issue_refund can execute
        if no other hard constraints or fraud/tier gates remain.
        """
        csp = module1_output.csp_report
        for cid in ("REF_C3", "REF_C9", "REF_C10"):
            if cid in csp.UNCERTAIN:
                csp.UNCERTAIN.remove(cid)
                if cid not in csp.SATISFIED:
                    csp.SATISFIED.append(cid)

        for field_name in ("return_pickup_status", "return_qc_status", "refund_trigger_status"):
            if field_name in csp.missing_fields_for_planner:
                csp.missing_fields_for_planner.remove(field_name)

        hard_uncertain = any(csp.constraint_severities.get(c) == "hard" for c in csp.UNCERTAIN)
        fraud_prob = float(uncertainty_state.fraud_probability)
        proposed_amt = float(case_state.proposed_refund_amount or case_state.amount_paid or 0.0)
        can_unlock = (
            not csp.hard_violation_exists
            and not csp.POTENTIALLY_MANIPULATED
            and not hard_uncertain
            and fraud_prob < 0.70
            and not (fraud_prob >= 0.35 and proposed_amt > 500.0)
        )
        if can_unlock and "APPROVE" not in csp.legal_actions_mask:
            csp.legal_actions_mask.append("APPROVE")

    def plan_and_step(
        self,
        case_state: CaseState,
        module1_output: Module1Output,
        uncertainty_state: UncertaintyState,
        target_goal: Optional[str] = None,
        previous_plan: Optional[List[str]] = None,
        simulate_gateway_failure: bool = False,
        simulate_forged_evidence: bool = False,
        simulate_qc_fail_condition: bool = False,
        simulate_qc_swap_fraud: bool = False,
        post_tool_callback: Optional[PostToolCallback] = None,
        bypass_guard: bool = False,
    ) -> Tuple[CaseState, Module2Output]:
        goal_type = target_goal or "GOAL_RESOLVE_CLAIM"
        pstate = build_planning_state(
            case_state,
            module1_output,
            uncertainty_state,
            global_thresholds=self.guard.global_thresholds,
        )

        replan_history: List[ReplanEvent] = []
        guard_blocks: List[str] = []
        executed_steps: List[ExecutionResult] = []
        replan_triggered = False

        pre_triggers = self.replanner.detect_triggers(
            case_state, module1_output, uncertainty_state, pstate, previous_plan=previous_plan
        )

        astar_res = self.planner.plan(pstate, goal_type=goal_type)
        planned_steps = list(astar_res.plan_steps)
        total_cost = astar_res.total_cost
        nodes_expanded = astar_res.nodes_expanded

        if pre_triggers and previous_plan is not None:
            replan_triggered = True
            for trig, reason in pre_triggers:
                replan_history.append(
                    self.replanner.build_event(
                        case_state.turn_id, trig, reason, previous_plan, planned_steps
                    )
                )

        if not astar_res.reachable:
            return case_state, Module2Output(
                goal_type=goal_type,
                planned_steps=[],
                executed_steps=[],
                next_interactive_action=None,
                plan_total_cost=0.0,
                nodes_expanded=nodes_expanded,
                replan_triggered=replan_triggered,
                replan_history=replan_history,
                guard_violations_prevented=guard_blocks,
                is_terminal=False,
                reachable=False,
                unreachable_reason=astar_res.unreachable_reason,
            )

        next_interactive: Optional[PlanAction] = None
        is_terminal = False
        active_policies = list(module1_output.topological_policy_order or module1_output.active_policies)

        idx = 0
        while idx < len(astar_res.actions):
            act = astar_res.actions[idx]

            # Pause cleanly at interactive steps for Customer or Human-Manager
            if act.interactive:
                next_interactive = act
                break

            # Pre-execution Safety Gate
            if bypass_guard:
                allowed, block_reason = True, None
            else:
                allowed, block_reason = self.guard.verify_before_execute(
                    act, case_state, module1_output, uncertainty_state
                )
            if not allowed:
                guard_blocks.append(block_reason or f"Blocked {act.name}")
                executed_steps.append(
                    ExecutionResult(
                        action_name=act.name,
                        executed=False,
                        blocked_by_guard=True,
                        block_reason=block_reason,
                    )
                )
                break

            # Execute non-interactive step
            updates = self.executor.execute(
                act.name,
                case_state,
                uncertainty_state,
                simulate_gateway_failure=simulate_gateway_failure,
                simulate_forged_evidence=simulate_forged_evidence,
                simulate_qc_fail_condition=simulate_qc_fail_condition,
                simulate_qc_swap_fraud=simulate_qc_swap_fraud,
            )

            # Live post-tool hook for MasterOrchestrator (runs Mod 3 Update #2 + Mod 1 Phase B before issue_refund)
            if post_tool_callback is not None and act.name in {
                "validate_submitted_evidence",
                "contact_external_verification",
                "perform_return_qc",
            }:
                module1_output, uncertainty_state = post_tool_callback(
                    act.name, updates, case_state, module1_output, uncertainty_state
                )
            elif act.name == "perform_return_qc" and updates.get("return_qc_status") == "passed":
                self._sync_standalone_qc_pass(case_state, module1_output, uncertainty_state)

            # Check if evidence validation or warehouse QC failed mid-plan -> dynamic replan
            if updates.get("verification_failed") or updates.get("qc_failed"):
                failed_check_tag = "RETURN_QC_CHECK" if updates.get("qc_failed") else "EVIDENCE_INTEGRITY"
                executed_steps.append(
                    ExecutionResult(
                        action_name=act.name,
                        executed=True,
                        state_updates=updates,
                        post_checks_passed=False,
                        failed_post_checks=[failed_check_tag],
                    )
                )
                replan_triggered = True
                old_steps = list(planned_steps)
                module1_output.csp_report.hard_violation_exists = True
                if updates.get("return_qc_status") == "failed_swap_tampered":
                    for cid in ("ABU_C1", "REF_C10"):
                        if cid not in module1_output.csp_report.POTENTIALLY_MANIPULATED:
                            module1_output.csp_report.POTENTIALLY_MANIPULATED.append(cid)
                elif updates.get("return_qc_status") == "failed_condition":
                    if "REF_C10" not in module1_output.csp_report.VIOLATED:
                        module1_output.csp_report.VIOLATED.append("REF_C10")
                else:
                    if "ABU_C1" not in module1_output.csp_report.POTENTIALLY_MANIPULATED:
                        module1_output.csp_report.POTENTIALLY_MANIPULATED.append("ABU_C1")

                if "APPROVE" in module1_output.csp_report.legal_actions_mask:
                    module1_output.csp_report.legal_actions_mask.remove("APPROVE")

                pstate = build_planning_state(
            case_state,
            module1_output,
            uncertainty_state,
            global_thresholds=self.guard.global_thresholds,
        )
                rev = self.planner.plan(pstate, goal_type="GOAL_RESOLVE_CLAIM")
                planned_steps = list(rev.plan_steps)
                reason = (
                    f"Warehouse return QC failed ({updates.get('return_qc_status')}); aborting refund initiation."
                    if updates.get("qc_failed")
                    else "Evidence validation detected fabricated document; replanning."
                )
                replan_history.append(
                    self.replanner.build_event(
                        case_state.turn_id,
                        ReplanTrigger.VERIFICATION_FAILED,
                        reason,
                        old_steps,
                        planned_steps,
                        blocked_actions=["issue_refund"],
                    )
                )
                astar_res = rev
                idx = 0
                continue

            # Post-execution policy checks for terminal actions
            post_ok, failed_checks = True, []
            if act.irreversible:
                post_ok, failed_checks = self.guard.verify_post_execution(active_policies, updates)

            executed_steps.append(
                ExecutionResult(
                    action_name=act.name,
                    executed=True,
                    state_updates=updates,
                    post_checks_passed=post_ok,
                    failed_post_checks=failed_checks,
                )
            )

            if not post_ok:
                replan_triggered = True
                old_steps = list(planned_steps)
                pstate = build_planning_state(
                    case_state,
                    module1_output,
                    uncertainty_state,
                    post_check_failed=True,
                    global_thresholds=self.guard.global_thresholds,
                )
                rev = self.planner.plan(pstate, goal_type="ESCALATE")
                planned_steps = list(rev.plan_steps)
                replan_history.append(
                    self.replanner.build_event(
                        case_state.turn_id,
                        ReplanTrigger.POST_CHECK_FAILED,
                        f"Post-execution checks failed: {failed_checks}",
                        old_steps,
                        planned_steps,
                    )
                )
                astar_res = rev
                idx = 0
                simulate_gateway_failure = False
                continue

            if act.category == "terminal":
                is_terminal = True
                break

            idx += 1

        return case_state, Module2Output(
            goal_type=goal_type,
            planned_steps=planned_steps,
            executed_steps=executed_steps,
            next_interactive_action=next_interactive,
            plan_total_cost=total_cost,
            nodes_expanded=nodes_expanded,
            replan_triggered=replan_triggered,
            replan_history=replan_history,
            guard_violations_prevented=guard_blocks,
            is_terminal=is_terminal,
            reachable=True,
        )

    @staticmethod
    def to_rl_feedback(output: Module2Output) -> Dict[str, Any]:
        """Module 4 (RL) feedback: cost, verification count, replans, guard blocks."""
        ver_actions = {
            "retrieve_transaction_record",
            "inspect_previous_claims",
            "validate_submitted_evidence",
            "contact_external_verification",
            "schedule_return_pickup",
            "perform_return_qc",
            "investigate_failed_refund",
        }
        ver_count = sum(1 for e in output.executed_steps if e.executed and e.action_name in ver_actions)
        return {
            "plan_cost": output.plan_total_cost,
            "verification_count": ver_count,
            "replan_count": len(output.replan_history),
            "guard_blocks_count": len(output.guard_violations_prevented),
            "is_terminal": output.is_terminal,
        }

    @staticmethod
    def to_agent_action_directive(output: Module2Output) -> Dict[str, Any]:
        """Module 5 (GenAI) directive: next interactive step, executed summary, replan info."""
        next_act = output.next_interactive_action.name if output.next_interactive_action else None
        status = (
            "TERMINAL_RESOLVED"
            if output.is_terminal
            else ("AWAITING_INTERACTION" if next_act else "BLOCKED_OR_UNREACHABLE")
        )
        return {
            "next_interactive_action": next_act,
            "executed_steps_summary": [
                {"action": e.action_name, "executed": e.executed, "blocked": e.blocked_by_guard}
                for e in output.executed_steps
            ],
            "decision_status": status,
            "replan_explanation": [r.reason for r in output.replan_history],
        }
