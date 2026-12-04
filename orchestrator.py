"""
Unified Two-Phase TurnOrchestrator (Modules 1 <-> 3 <-> 2 <-> 4).
Breaks circular dependencies across:
  - Module 1 (Graphs / Search / CSP / Minimax)
  - Module 3 (Bayesian Uncertainty & Post-Tool Re-Entry)
  - Module 4 (Hybrid NLU + Masked Discrete CQL)
  - Module 2 (A* Sequential Planning, ExecutionGuard & Dynamic Replanning)
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class TurnResult:
    updated_case_state: Any
    module1_output: Any
    module2_output: Any
    module3_output: Any
    rl_state_vector: Dict[str, Any]
    agent_context: Dict[str, Any]
    nlu_output: Optional[Any] = None
    rl_decision: Optional[Any] = None


class TurnOrchestrator:
    """
    Two-phase per-turn orchestrator breaking circular dependencies across
    Module 1 (Graphs/Search/CSP/Minimax), Module 3 (Bayesian Uncertainty),
    Module 4 (NLU + Discrete CQL), and Module 2 (Sequential Planning & Replanning).
    """

    def __init__(
        self,
        policy_path: Optional[str] = None,
        mock_db_path: Optional[str] = None,
        fraud_cases_path: Optional[str] = None,
        nlu_extractor: Optional[Any] = None,
        rl_policy: Optional[Any] = None,
    ):
        from module1.module1_pipeline import Module1Engine
        from module2.module2_pipeline import Module2Engine
        from module3.module3_pipeline import Module3Engine
        from module4.nlu_extractor import NLUExtractor as HybridNLU

        self.m1 = Module1Engine(policy_path=policy_path, mock_db_path=mock_db_path)
        self.m2 = Module2Engine(policy_path=policy_path, mock_db_path=mock_db_path)
        self.m3 = Module3Engine(fraud_cases_path=fraud_cases_path)
        self.nlu_extractor = nlu_extractor or HybridNLU()
        self.rl_policy = rl_policy
        self._belief_histories: Dict[str, List[Any]] = {}
        self._nlu_histories: Dict[str, List[Any]] = {}

    def step_turn(
        self,
        case_state: Any,
        nlu_output: Any,
        target_goal: Optional[str] = None,
        previous_plan: Optional[List[str]] = None,
        tool_observations: Optional[List[Any]] = None,
        simulate_gateway_failure: bool = False,
        simulate_forged_evidence: bool = False,
        simulate_qc_fail_condition: bool = False,
        simulate_qc_swap_fraud: bool = False,
    ) -> TurnResult:
        from module3.schemas import EvidenceObservation

        history = self._belief_histories.setdefault(case_state.case_id, [])

        # 1. Mod 1 Phase A: Graphs + Search
        phase_a = self.m1.run_phase_a_graphs_and_search(case_state, nlu_output)
        case_state = phase_a["case_state"]
        signals = phase_a["uncertainty_signals"]

        # 2. Mod 3 Update #1 (Pre-Decision Belief Update)
        m3_out = self.m3.assess_uncertainty(
            case_state=case_state,
            module1_signals=signals,
            nlu_output=nlu_output,
            tool_observations=tool_observations,
            belief_history=history,
            turn_id=case_state.turn_id,
            phase="pre_decision",
        )
        unc_state = self.m3.to_module1_uncertainty_state(m3_out)

        # 3. Mod 1 Phase B: Diagnostic CSP + Minimax Alpha-Beta
        m1_out = self.m1.run_phase_b_csp_and_minimax(
            case_state, nlu_output, unc_state, phase_a, compute_plain_baseline=False
        )

        # 3b. Optional Masked Offline RL Decision (Module 4D) -> target_goal for Module 2
        rl_dec = None
        if target_goal is None and self.rl_policy is not None:
            from module4.rl_env_spec import extract_state_vector
            from module4.schemas import LEGAL_MASK_FROM_MODULE1

            s_vec = extract_state_vector(
                case_state, m1_out, None, m3_out, nlu_output, turn_idx=case_state.turn_id
            )
            l_mask = LEGAL_MASK_FROM_MODULE1(m1_out.csp_report.legal_actions_mask)
            rl_dec = self.rl_policy.select_action(
                s_vec, l_mask, {"minimax_recommended_action": m1_out.minimax_result.recommended_action}
            )
            target_goal = rl_dec.planner_goal

        # 4. Mod 2: A* Plan + ExecutionGuard + Tool Execution with Live Post-Tool Re-Entry
        state_box: Dict[str, Any] = {"m1": m1_out, "m3": m3_out, "unc": unc_state}

        def _post_tool_hook(action_name, updates, cur_cs, cur_m1, cur_unc):
            post_obs = list(tool_observations or [])
            if action_name == "perform_return_qc":
                qc_res = updates.get("return_qc_status")
                if qc_res == "failed_swap_tampered":
                    post_obs.append(
                        EvidenceObservation(
                            source_type="warehouse_return_qc",
                            field="return_qc_status",
                            outcome="refutes_claim",
                            metadata_tampered=True,
                            quality_score=0.05,
                        )
                    )
                elif qc_res == "failed_condition":
                    post_obs.append(
                        EvidenceObservation(
                            source_type="warehouse_return_qc",
                            field="return_qc_status",
                            outcome="refutes_claim",
                            quality_score=0.20,
                        )
                    )
                elif qc_res == "passed":
                    post_obs.append(
                        EvidenceObservation(
                            source_type="warehouse_return_qc",
                            field="return_qc_status",
                            outcome="supports_claim",
                            quality_score=0.94,
                        )
                    )
            elif updates.get("verification_failed") or updates.get("evidence_integrity_label") == "fabricated":
                post_obs.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db",
                        field="evidence_verification_status",
                        outcome="refutes_claim",
                        metadata_tampered=True,
                        quality_score=0.05,
                    )
                )
            elif updates.get("evidence_verification_status") == "verified":
                post_obs.append(
                    EvidenceObservation(
                        source_type="internal_order_payment_db",
                        field="evidence_verification_status",
                        outcome="supports_claim",
                        quality_score=0.95,
                    )
                )

            new_m3 = self.m3.assess_uncertainty(
                case_state=cur_cs,
                module1_signals=signals,
                nlu_output=nlu_output,
                tool_observations=post_obs,
                belief_history=state_box["m3"].belief_history,
                turn_id=cur_cs.turn_id,
                phase="post_tool",
            )
            new_unc = self.m3.to_module1_uncertainty_state(new_m3)
            new_m1 = self.m1.run_phase_b_csp_and_minimax(
                cur_cs, nlu_output, new_unc, phase_a, compute_plain_baseline=False
            )
            state_box["m3"] = new_m3
            state_box["unc"] = new_unc
            state_box["m1"] = new_m1
            return new_m1, new_unc

        case_state, m2_out = self.m2.plan_and_step(
            case_state=case_state,
            module1_output=m1_out,
            uncertainty_state=unc_state,
            target_goal=target_goal,
            previous_plan=previous_plan,
            simulate_gateway_failure=simulate_gateway_failure,
            simulate_forged_evidence=simulate_forged_evidence,
            simulate_qc_fail_condition=simulate_qc_fail_condition,
            simulate_qc_swap_fraud=simulate_qc_swap_fraud,
            post_tool_callback=_post_tool_hook,
        )

        m1_out = state_box["m1"]
        m3_out = state_box["m3"]
        self._belief_histories[case_state.case_id] = m3_out.belief_history

        rl_vec = {
            **self.m1.to_rl_state_vector(m1_out),
            "uncertainty_features": self.m3.to_rl_uncertainty_features(m3_out),
            "planner_feedback": self.m2.to_rl_feedback(m2_out),
        }
        agent_ctx = {
            "policy_verification": self.m1.to_agent_explanation_context(m1_out),
            "fraud_analysis": self.m3.to_fraud_analysis_context(m3_out),
            "action_directive": self.m2.to_agent_action_directive(m2_out),
        }

        return TurnResult(
            updated_case_state=case_state,
            module1_output=m1_out,
            module2_output=m2_out,
            module3_output=m3_out,
            rl_state_vector=rl_vec,
            agent_context=agent_ctx,
            nlu_output=nlu_output,
            rl_decision=rl_dec,
        )

    def step_turn_from_text(
        self,
        case_state: Any,
        raw_utterance: str,
        previous_plan: Optional[List[str]] = None,
        tool_observations: Optional[List[Any]] = None,
        simulate_gateway_failure: bool = False,
        simulate_forged_evidence: bool = False,
    ) -> TurnResult:
        """Full M4 NLU -> M1-A -> M3 -> M1-B -> M4 CQL -> M2 end-to-end turn."""
        from module4.rl_env_spec import extract_state_vector
        from module4.schemas import LEGAL_MASK_FROM_MODULE1

        nlu_hist = self._nlu_histories.setdefault(case_state.case_id, [])
        nlu_out = self.nlu_extractor.extract(
            raw_utterance,
            turn_id=case_state.turn_id,
            previous_turns=nlu_hist,
        )
        nlu_hist.append(nlu_out)

        # Run initial M1-A -> M3 -> M1-B to get state vector & legal mask for CQL
        res = self.step_turn(
            case_state=case_state,
            nlu_output=nlu_out,
            previous_plan=previous_plan,
            tool_observations=tool_observations,
            simulate_gateway_failure=simulate_gateway_failure,
            simulate_forged_evidence=simulate_forged_evidence,
        )
        if self.rl_policy is not None:
            s_vec = extract_state_vector(
                res.updated_case_state,
                res.module1_output,
                res.module2_output,
                res.module3_output,
                nlu_out,
                turn_idx=res.updated_case_state.turn_id,
            )
            l_mask = LEGAL_MASK_FROM_MODULE1(res.module1_output.csp_report.legal_actions_mask)
            rl_dec = self.rl_policy.select_action(
                s_vec,
                l_mask,
                {"minimax_recommended_action": res.module1_output.minimax_result.recommended_action},
            )
            res.rl_decision = rl_dec
        return res
