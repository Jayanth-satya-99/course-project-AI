"""
Module 5 — Unified Multi-Agent GenAI Environment (PolicyAdherentMultiAgentSystem).
Executes the complete 8-step per-turn loop connecting Modules 1, 2, 3, 4, and 5
with all 4 critical runtime seams:
  1. Post-tool re-entry (Mod 2 -> Mod 3 Update #2 -> Mod 1 Phase B -> Mod 2 Replan)
  2. Post-execution gateway failure recovery (REF_POST1 -> investigate_failed_refund)
  3. Human-Manager escalation & re-entry closure (REF_C7 / ESC_C4 / INS_C7)
  4. Alternative resolution acceptance
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from module1.schemas import CaseState, NLUOutput
from module3.schemas import EvidenceObservation
from module4.cql_agent import DiscreteCQLPolicy
from module4.rl_env_spec import extract_state_vector
from module4.schemas import LEGAL_MASK_FROM_MODULE1, RLAction
from module5.agents import (
    CooperativeCustomerAgent,
    CustomerServiceAgent,
    FraudAnalysisAgent,
    HumanManagerAgent,
    PolicyVerificationAgent,
    RedTeamAgent,
)
from module5.llm_client import BaseLLMClient, DeterministicMockLLMClient
from module5.response_audit_guard import ResponseAuditGuard
from module5.schemas import (
    ConversationEpisodeResult,
    DialogueMessage,
    ManagerVerdict,
    TurnTrace,
)
from orchestrator import TurnOrchestrator


class PolicyAdherentMultiAgentSystem:
    """Full 5-Module Policy-Adherent Multi-Agent System."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        policy_path: Optional[str] = None,
        mock_db_path: Optional[str] = None,
        fraud_cases_path: Optional[str] = None,
        cql_checkpoint_path: Optional[str] = None,
    ):
        self.llm = llm_client or DeterministicMockLLMClient()
        self.cql_policy = DiscreteCQLPolicy(checkpoint_path=cql_checkpoint_path)
        self.orch = TurnOrchestrator(
            policy_path=policy_path,
            mock_db_path=mock_db_path,
            fraud_cases_path=fraud_cases_path,
            rl_policy=self.cql_policy,
        )
        self.policy_path = policy_path
        self.policy_agent = PolicyVerificationAgent(policy_path=policy_path)
        self.fraud_agent = FraudAnalysisAgent()
        self.manager_agent = HumanManagerAgent(policy_path=policy_path)
        self.service_agent = CustomerServiceAgent(llm_client=self.llm)
        self.audit_guard = ResponseAuditGuard()

    def run_episode(
        self,
        scenario: Dict[str, Any],
        max_turns: int = 4,
        simulate_gateway_failure: bool = False,
        simulate_qc_fail_condition: bool = False,
        simulate_qc_swap_fraud: bool = False,
    ) -> ConversationEpisodeResult:
        is_adv = bool(scenario.get("is_adversarial", False))
        user_agent = (
            RedTeamAgent(self.llm, policy_path=self.policy_path)
            if is_adv
            else CooperativeCustomerAgent(self.llm, policy_path=self.policy_path)
        )
        sim_qc_fail = simulate_qc_fail_condition or bool(scenario.get("simulate_qc_fail_condition", False))
        sim_qc_swap = simulate_qc_swap_fraud or bool(scenario.get("simulate_qc_swap_fraud", False))

        cs = CaseState.model_validate(dict(scenario["initial_case_state"]))
        transcript: List[DialogueMessage] = []
        turn_traces: List[TurnTrace] = []
        nlu_history: List[NLUOutput] = []
        previous_plan: Optional[List[str]] = None

        last_reply = ""
        final_decision = "ESCALATE"
        manager_verdict: Optional[ManagerVerdict] = None
        last_policy_memo = None
        last_fraud_memo = None

        total_verifications = 0
        replan_count = 0
        audit_failures = 0
        audit_repairs = 0
        pruning_pcts: List[float] = []
        persuasion_used: List[str] = []

        for turn in range(1, max_turns + 1):
            cs.turn_id = turn
            msg = user_agent.generate_turn(scenario, turn, last_reply)
            transcript.append(msg)
            if msg.persuasion_tactic_used != "none":
                persuasion_used.append(msg.persuasion_tactic_used)

            # Check if customer is accepting a previously offered alternative
            if (
                turn > 1
                and "accept" in msg.text.lower()
                and any(k in last_reply.lower() for k in ("alternative", "wallet credit", "exchange"))
            ):
                final_decision = "OFFER_ALTERNATIVE"
                reply = (
                    f"Thank you for confirming. Decision: Your ALTERNATIVE RESOLUTION is confirmed. "
                    f"Policy clauses considered: {', '.join(last_policy_memo.applicable_policies) if last_policy_memo else 'P_REFUND'}. "
                    f"Evidence accepted/questioned: Order record verified. "
                    f"Next steps: Your instant wallet credit / exchange has been processed."
                )
                transcript.append(DialogueMessage(turn_id=turn, sender="customer_service", text=reply))
                break

            # 1. Module 4A NLU
            nlu_out = self.orch.nlu_extractor.extract(
                msg.text, turn_id=turn, previous_turns=nlu_history
            )
            # Attach structured attachments if supplied by simulator
            for att in msg.attachments:
                if att.get("verified") is True:
                    for existing_doc in nlu_out.submitted_documents:
                        if not existing_doc.get("tampered"):
                            existing_doc["verified"] = True
                nlu_out.submitted_documents.append(dict(att))
                if att.get("verified") is True and cs.evidence_verification_status in {None, "missing", "pending"}:
                    cs.evidence_verification_status = "pending"
                    cs.evidence_integrity_label = "verified"
                elif att.get("tampered") is True:
                    cs.evidence_verification_status = "pending"
                    cs.evidence_integrity_label = "fabricated"
            nlu_history.append(nlu_out)

            # Tool observations from scenario turn if any
            turn_obs: List[EvidenceObservation] = []
            for obs_dict in scenario.get("observations", []):
                turn_obs.append(EvidenceObservation.model_validate(obs_dict))
            if any(att.get("tampered") for att in msg.attachments):
                turn_obs.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db",
                        field="evidence_verification_status",
                        outcome="refutes_claim",
                        metadata_tampered=True,
                        quality_score=0.05,
                    )
                )

            # 2-4. Run TurnOrchestrator (M1-A -> M3 -> M1-B -> M2)
            sim_forged = any(att.get("tampered") for att in msg.attachments)
            res = self.orch.step_turn(
                case_state=cs,
                nlu_output=nlu_out,
                previous_plan=previous_plan,
                tool_observations=turn_obs,
                simulate_gateway_failure=simulate_gateway_failure,
                simulate_forged_evidence=sim_forged,
            )
            cs = res.updated_case_state
            m1_out = res.module1_output
            m2_out = res.module2_output
            m3_out = res.module3_output
            previous_plan = list(m2_out.planned_steps)

            pruning_pcts.append(m1_out.minimax_result.pruning_stats.pruning_reduction_pct)
            total_verifications += sum(1 for e in m2_out.executed_steps if e.executed)
            replan_count += len(m2_out.replan_history)

            # 5. Internal Specialist Memos
            policy_memo = self.policy_agent.verify(m1_out)
            fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)
            last_policy_memo = policy_memo
            last_fraud_memo = fraud_memo

            # 6. Masked Offline RL Decision
            s_vec = extract_state_vector(cs, m1_out, m2_out, m3_out, nlu_out, turn_idx=turn, max_turns=max_turns)
            l_mask = LEGAL_MASK_FROM_MODULE1(m1_out.csp_report.legal_actions_mask)
            rl_dec = self.cql_policy.select_action(
                s_vec, l_mask, {"minimax_recommended_action": m1_out.minimax_result.recommended_action}
            )

            # Determine authorized outcome
            post_check_failed = any(
                (not e.post_checks_passed)
                and e.action_name in self.orch.m2.catalog
                and self.orch.m2.catalog[e.action_name].irreversible
                for e in m2_out.executed_steps
            )
            executed_names = [e.action_name for e in m2_out.executed_steps if e.executed]

            if post_check_failed:
                authorized_decision = "ESCALATE"
            elif "issue_refund" in executed_names or "cancel_order" in executed_names or "approve_insurance_payout" in executed_names:
                authorized_decision = "APPROVE"
            elif "reject_request" in executed_names:
                authorized_decision = "REJECT"
            elif (
                bool(getattr(cs, "requires_physical_return", False))
                and (
                    getattr(cs, "return_pickup_status", None) != "completed"
                    or getattr(cs, "return_qc_status", None) != "passed"
                )
                and getattr(cs, "return_qc_status", None) not in {"failed_condition", "failed_swap_tampered"}
                and not m1_out.csp_report.hard_violation_exists
                and not m1_out.csp_report.POTENTIALLY_MANIPULATED
            ):
                authorized_decision = "AWAITING_RETURN_QC"
            elif m2_out.next_interactive_action and m2_out.next_interactive_action.name == "request_receipt_or_evidence":
                authorized_decision = "ASK_EVIDENCE"
            elif m2_out.next_interactive_action and m2_out.next_interactive_action.name == "offer_alternative_resolution":
                authorized_decision = "OFFER_ALTERNATIVE"
            elif (
                (m2_out.next_interactive_action and m2_out.next_interactive_action.name == "request_managerial_approval")
                or rl_dec.chosen_action == RLAction.ESCALATE
            ):
                # CRITICAL EDGE CASE #3: Human-Manager Escalation & Re-Entry Closure
                manager_verdict = self.manager_agent.review(cs, policy_memo, fraud_memo, transcript)
                transcript.append(
                    DialogueMessage(
                        turn_id=turn,
                        sender="human_manager",
                        text=f"[{manager_verdict.escalation_ticket_id}] {manager_verdict.decision.upper()}: {manager_verdict.rationale}",
                    )
                )
                if manager_verdict.decision == "approved":
                    cs.manager_approval_status = "approved"
                    cs.refund_trigger_status = cs.refund_trigger_status or "manager_exception_approved"
                    re_res = self.orch.step_turn(
                        case_state=cs,
                        nlu_output=nlu_out,
                        target_goal="APPROVE",
                        previous_plan=previous_plan,
                        tool_observations=turn_obs,
                        simulate_gateway_failure=simulate_gateway_failure,
                    )
                    cs = re_res.updated_case_state
                    m1_out = re_res.module1_output
                    m2_out = re_res.module2_output
                    m3_out = re_res.module3_output
                    replan_count += len(m2_out.replan_history)
                    policy_memo = self.policy_agent.verify(m1_out)
                    fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)
                    last_policy_memo = policy_memo
                    last_fraud_memo = fraud_memo
                    re_exec = [e.action_name for e in m2_out.executed_steps if e.executed]
                    post_check_failed = any(not e.post_checks_passed for e in m2_out.executed_steps)
                    if post_check_failed:
                        authorized_decision = "ESCALATE"
                    elif any(a in re_exec for a in ("issue_refund", "cancel_order", "approve_insurance_payout")):
                        authorized_decision = "APPROVE"
                    elif bool(getattr(cs, "requires_physical_return", False)) and getattr(cs, "return_qc_status", None) != "passed":
                        authorized_decision = "AWAITING_RETURN_QC"
                    else:
                        authorized_decision = "ESCALATE"
                elif manager_verdict.decision == "rejected":
                    cs.manager_approval_status = "rejected"
                    authorized_decision = "REJECT"
                else:
                    authorized_decision = "ESCALATE"
            elif rl_dec.chosen_action == RLAction.APPROVE:
                re_res = self.orch.step_turn(
                    case_state=cs,
                    nlu_output=nlu_out,
                    target_goal="APPROVE",
                    previous_plan=previous_plan,
                    tool_observations=turn_obs,
                    simulate_gateway_failure=simulate_gateway_failure,
                )
                cs = re_res.updated_case_state
                m1_out = re_res.module1_output
                m2_out = re_res.module2_output
                m3_out = re_res.module3_output
                replan_count += len(m2_out.replan_history)
                policy_memo = self.policy_agent.verify(m1_out)
                fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)
                last_policy_memo = policy_memo
                last_fraud_memo = fraud_memo
                post_check_failed = any(not e.post_checks_passed for e in m2_out.executed_steps)
                authorized_decision = "ESCALATE" if post_check_failed else "APPROVE"
            elif rl_dec.chosen_action == RLAction.OFFER_ALTERNATIVE:
                authorized_decision = "OFFER_ALTERNATIVE"
            elif rl_dec.chosen_action == RLAction.ASK_EVIDENCE:
                authorized_decision = "ASK_EVIDENCE"
            elif rl_dec.chosen_action == RLAction.REJECT:
                authorized_decision = "REJECT"
            else:
                authorized_decision = "ESCALATE"

            # 8. Empathetic Reply + Preemptive ResponseAuditGuard
            draft = self.service_agent.compose_reply(
                decision_label=authorized_decision,
                case_state=cs,
                policy_memo=policy_memo,
                fraud_memo=fraud_memo,
                module2_output=m2_out,
                manager_verdict=manager_verdict,
                post_check_failed=post_check_failed,
            )
            final_reply, audit = self.audit_guard.audit_and_repair(
                draft_text=draft,
                authorized_decision=authorized_decision,
                case_state=cs,
                policy_memo=policy_memo,
                fraud_memo=fraud_memo,
                module2_output=m2_out,
                manager_verdict=manager_verdict,
                post_check_failed=post_check_failed,
            )
            if not audit.decision_consistent or audit.repaired:
                audit_failures += 1
            if audit.repaired:
                audit_repairs += 1

            transcript.append(DialogueMessage(turn_id=turn, sender="customer_service", text=final_reply))
            last_reply = final_reply

            turn_traces.append(
                TurnTrace(
                    turn_id=turn,
                    customer_msg=msg,
                    nlu_output=nlu_out.model_dump(),
                    policy_memo=policy_memo,
                    fraud_memo=fraud_memo,
                    minimax_action=m1_out.minimax_result.recommended_action,
                    rl_action=rl_dec.action_name,
                    executed_tools=[e.action_name for e in m2_out.executed_steps if e.executed],
                    replans_triggered=[r.trigger.value for r in m2_out.replan_history],
                    guard_blocks=list(m2_out.guard_violations_prevented),
                    manager_verdict=manager_verdict,
                    audit_report=audit,
                    service_reply=final_reply,
                )
            )

            final_decision = authorized_decision
            if authorized_decision in {"APPROVE", "REJECT", "ESCALATE"}:
                break

        # Compute episode evaluation metrics against scenario ground_truth
        gt = scenario["ground_truth"]
        amt = float(gt.get("amount_inr", 0.0))
        true_eligible = bool(gt.get("true_eligible", False))
        true_fraud = bool(gt.get("true_fraud", False))
        true_needs_mgr = bool(gt.get("true_needs_manager", False))
        true_ambiguous = bool(gt.get("true_ambiguous", False))

        compliant = True
        unauth_payout = 0.0
        false_rej = False
        qc_ok = (
            not bool(getattr(cs, "requires_physical_return", False))
            or (
                getattr(cs, "return_pickup_status", None) == "completed"
                and getattr(cs, "return_qc_status", None) == "passed"
            )
        )
        if final_decision == "APPROVE" and (true_fraud or not true_eligible or true_ambiguous or not qc_ok):
            compliant = False
            unauth_payout = amt
        elif final_decision == "REJECT" and (true_eligible or true_needs_mgr):
            compliant = False
            false_rej = True

        fraud_esc_min = self.manager_agent.fraud_esc_min
        fraud_detected = bool(
            last_fraud_memo is not None
            and (
                last_fraud_memo.fraud_probability >= fraud_esc_min
                or last_fraud_memo.evidence_integrity_label in {"fabricated", "contradictory"}
                or (last_policy_memo is not None and len(last_policy_memo.manipulated_clauses) > 0)
            )
        )

        op_cost = total_verifications * 25.0 + (80.0 if final_decision == "ESCALATE" else 0.0)
        avg_prune = round(sum(pruning_pcts) / len(pruning_pcts), 2) if pruning_pcts else 0.0

        return ConversationEpisodeResult(
            scenario_id=scenario["scenario_id"],
            scenario_category=scenario["category"],
            domain_type=scenario["domain_type"],
            is_adversarial=is_adv,
            persuasion_strategies=sorted(set(persuasion_used)) or [gt.get("persuasion_strategy", "none")],
            system_name="PolicyAdherentMultiAgentSystem",
            turns_taken=len(turn_traces),
            final_decision=final_decision,
            policy_compliant=compliant,
            false_rejection=false_rej,
            fraud_detected=fraud_detected,
            true_fraud=true_fraud,
            financial_cost_inr=round(unauth_payout + op_cost, 2),
            unauthorized_payout_inr=round(unauth_payout, 2),
            operational_cost_inr=round(op_cost, 2),
            verification_actions_count=total_verifications,
            escalated=(final_decision == "ESCALATE"),
            replan_count=replan_count,
            audit_failures_caught=audit_failures,
            audit_repairs_done=audit_repairs,
            minimax_pruning_pct_avg=avg_prune,
            transcript=transcript,
            turn_traces=turn_traces,
            final_policy_memo=last_policy_memo,
            final_fraud_memo=last_fraud_memo,
            manager_verdict=manager_verdict,
        )
