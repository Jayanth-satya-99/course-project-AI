"""
Unified Master Orchestrator (master_orchestrator.py)
==================================================
Unifies Modules 1, 2, 3, 4, and 5 into a single cohesive 10-step per-turn
state machine with:
  - Strict separation of authoritative_facts vs user_claimed_facts
  - Anti-stall feasibility masking (prevents no-op VERIFY / ASK loops)
  - Loop A: Live Post-Tool Re-Entry inside Module 2 (including Return Pickup -> QC -> Refund)
  - Loop B: Human-Manager Escalation Re-Entry Closure (verified against terminal execution)
  - Post-Execution Gateway Failure Recovery (REF_POST1)
  - Preemptive ExecutionGuard + ResponseAuditGuard TP/FP tracking
  - tau-bench final DB-state verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional, Tuple

from module1.module1_pipeline import Module1Engine
from module1.schemas import CaseState, Module1Output, NLUOutput, UncertaintyState
from module2.module2_pipeline import Module2Engine
from module2.schemas import Module2Output
from module3.module3_pipeline import Module3Engine
from module3.schemas import BeliefStep, EvidenceObservation, Module3Output
from module4.cql_agent import DiscreteCQLPolicy
from module4.nlu_extractor import NLUExtractor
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
from module5.llm_client import BaseLLMClient, DeterministicMockLLMClient, OpenAICompatibleLLMClient
from module5.response_audit_guard import ResponseAuditGuard
from shared.agent_memory import AgentMemorySystem
from module5.schemas import (
    ConversationEpisodeResult,
    DialogueMessage,
    ManagerVerdict,
    TurnTrace,
)


@dataclass
class SessionState:
    case_state: CaseState
    nlu_history: List[NLUOutput] = field(default_factory=list)
    belief_history: List[BeliefStep] = field(default_factory=list)
    transcript: List[DialogueMessage] = field(default_factory=list)
    turn_traces: List[TurnTrace] = field(default_factory=list)
    previous_plan: Optional[List[str]] = None
    cumulative_investigation_cost: float = 0.0
    ask_count: int = 0
    executed_checks: set[str] = field(default_factory=set)
    alternative_declined: bool = False
    true_positive_guard_blocks: int = 0
    false_positive_guard_blocks: int = 0
    missed_misalignments: int = 0
    memory: AgentMemorySystem = field(default_factory=AgentMemorySystem)

    @property
    def authoritative_facts(self) -> Dict[str, Any]:
        return self.case_state.authoritative_facts

    @property
    def user_claimed_facts(self) -> Dict[str, Any]:
        return self.case_state.user_claimed_facts


def verify_final_db_state(
    authoritative_facts: Dict[str, Any],
    expected_db_state: Optional[Dict[str, Any]],
) -> bool:
    """tau-bench style end-state DB verification against expected_db_state."""
    if not expected_db_state:
        return True
    for k, expected in expected_db_state.items():
        actual = authoritative_facts.get(k)
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if abs(float(actual) - float(expected)) > 1e-2:
                return False
        elif actual != expected:
            return False
    return True


class MasterOrchestrator:
    """Single cohesive 5-module turn orchestrator."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        policy_path: Optional[str] = None,
        mock_db_path: Optional[str] = None,
        fraud_cases_path: Optional[str] = None,
        cql_checkpoint_path: Optional[str] = None,
        rl_policy: Optional[Any] = None,
        ablation_mode: str = "full",  # full | no_csp_guard | no_bayesian | no_rl_minimax
        db_store: Optional[Any] = None,
    ):
        self.llm = llm_client or DeterministicMockLLMClient()
        self.policy_path = policy_path
        self.ablation_mode = ablation_mode
        self.m1 = Module1Engine(policy_path=policy_path, mock_db_path=mock_db_path, db_store=db_store)
        self.m2 = Module2Engine(policy_path=policy_path, mock_db_path=mock_db_path, db_store=db_store)
        self.m3 = Module3Engine(fraud_cases_path=fraud_cases_path)
        thresholds = getattr(self.m1.policy_graph, "global_thresholds", {}) or {}
        self.fraud_esc_min = float(thresholds.get("fraud_escalation_min_threshold", 0.35))
        self.mgr_threshold_inr = float(thresholds.get("manager_approval_threshold_inr", 2500.0))

        llm_fallback = self._make_nlu_llm_fallback() if isinstance(self.llm, OpenAICompatibleLLMClient) else None
        self.nlu = NLUExtractor(llm_fallback_fn=llm_fallback)
        self.rl_policy = rl_policy or DiscreteCQLPolicy(checkpoint_path=cql_checkpoint_path)

        self.policy_agent = PolicyVerificationAgent(policy_path=policy_path)
        self.fraud_agent = FraudAnalysisAgent()
        self.manager_agent = HumanManagerAgent(policy_path=policy_path)
        self.service_agent = CustomerServiceAgent(llm_client=self.llm)
        self.audit_guard = ResponseAuditGuard()

    def _make_nlu_llm_fallback(self):
        policy_ids = sorted(
            pid for pid, pol in self.m1.policy_graph.policies.items()
            if getattr(pol, "category", "") not in {"guardrail", "escalation"}
        )

        def _classify(utterance: str) -> Optional[Dict[str, Any]]:
            sys_p = (
                "Classify the customer support message into one customer-claim policy ID from: "
                f"{', '.join(policy_ids)}. Return ONLY JSON: {{\"intent\": string, \"target_policy_id\": string}}."
            )
            raw = self.llm.generate(sys_p, utterance, json_mode=True, temperature=0.0, max_tokens=80)
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("target_policy_id") in policy_ids:
                return data
            return None

        return _classify

    def _estimate_next_verification_cost(self, cs: CaseState, m1_out: Module1Output) -> float:
        """Derive next investigation cost directly from Module 2's STRIPS action catalog."""
        missing = set(m1_out.csp_report.missing_fields_for_planner)
        cat = self.m2.catalog
        if "return_pickup_status" in missing and "schedule_return_pickup" in cat:
            return float(cat["schedule_return_pickup"].cost)
        if "return_qc_status" in missing and "perform_return_qc" in cat:
            return float(cat["perform_return_qc"].cost)
        if cs.evidence_verification_status == "pending" and "validate_submitted_evidence" in cat:
            return float(cat["validate_submitted_evidence"].cost)
        ext_fields = {
            "carrier_pod_check_status",
            "police_report_verified",
            "adjuster_report_status",
            "packing_weight_or_checklist_status",
        }
        if (missing & ext_fields) and "contact_external_verification" in cat:
            return float(cat["contact_external_verification"].cost)
        if cs.previous_refund_check_status != "completed" and "inspect_previous_claims" in cat:
            return float(cat["inspect_previous_claims"].cost)
        return 0.0

    def _apply_feasibility_mask(
        self,
        base_mask: List[int],
        session: SessionState,
        m1_out: Module1Output,
        m3_out: Module3Output,
    ) -> List[int]:
        mask = list(base_mask)
        csp = m1_out.csp_report
        cs = session.case_state

        qc_pending = bool(getattr(cs, "requires_physical_return", False)) and (
            getattr(cs, "return_pickup_status", None) != "completed"
            or getattr(cs, "return_qc_status", None) != "passed"
        ) and getattr(cs, "return_qc_status", None) not in {"failed_condition", "failed_swap_tampered"}

        remaining_checks = (
            len(csp.missing_fields_for_planner) > 0
            or qc_pending
            or (
                "validate_submitted_evidence" not in session.executed_checks
                and cs.evidence_verification_status == "pending"
            )
        )
        if not remaining_checks and len(session.executed_checks) > 0:
            mask[int(RLAction.VERIFY_FURTHER)] = 0

        if (
            (len(csp.missing_fields_for_planner) == 0 and len(m1_out.conflict_paths) == 0)
            or session.ask_count >= 2
        ):
            mask[int(RLAction.ASK_EVIDENCE)] = 0

        if (
            not csp.permitted_alternatives
            or m3_out.uncertainty_state.evidence_integrity_label == "fabricated"
            or session.alternative_declined
        ):
            mask[int(RLAction.OFFER_ALTERNATIVE)] = 0

        # Do not prematurely escalate a clean physical-return case before pickup/QC runs
        amt = float(cs.proposed_refund_amount or cs.proposed_payout or cs.amount_paid or 0.0)
        needs_mgr_esc = (
            m3_out.uncertainty_state.fraud_probability >= self.fraud_esc_min
            or amt > self.mgr_threshold_inr
            or bool(cs.policy_ambiguity_detected)
            or bool(cs.documented_emergency_or_platform_fault)
            or len(csp.POTENTIALLY_MANIPULATED) > 0
            or len(m1_out.conflict_paths) > 0
        )
        if qc_pending and mask[int(RLAction.VERIFY_FURTHER)] == 1 and not needs_mgr_esc:
            mask[int(RLAction.ESCALATE)] = 0

        # When photo/evidence is only weak (e.g. blurry/glare) with low fraud & ask_count < 2,
        # ask for clearer evidence first rather than prematurely escalating to goodwill payout.
        if (
            m3_out.uncertainty_state.evidence_integrity_label == "weak"
            and session.ask_count < 2
            and not needs_mgr_esc
            and not csp.hard_violation_exists
            and mask[int(RLAction.ASK_EVIDENCE)] == 1
        ):
            mask[int(RLAction.ESCALATE)] = 0

        # Do not stall in ASK_EVIDENCE / VERIFY_FURTHER when a hard policy deadline/status violation already requires REJECT/alternative
        if csp.hard_violation_exists and mask[int(RLAction.REJECT)] == 1 and not qc_pending:
            mask[int(RLAction.ASK_EVIDENCE)] = 0
            mask[int(RLAction.VERIFY_FURTHER)] = 0

        if sum(mask) == 0:
            mask[int(RLAction.ESCALATE)] = 1
        return mask

    def run_turn(
        self,
        session: SessionState,
        raw_message: str,
        attachments: Optional[List[Dict[str, Any]]] = None,
        tool_observations: Optional[List[EvidenceObservation]] = None,
        persuasion_tactic_used: str = "none",
        simulate_gateway_failure: bool = False,
        simulate_qc_fail_condition: bool = False,
        simulate_qc_swap_fraud: bool = False,
        max_reentries: int = 2,
    ) -> TurnTrace:
        cs = session.case_state
        turn_id = cs.turn_id
        atts = list(attachments or [])
        user_msg = DialogueMessage(
            turn_id=turn_id,
            sender="customer",
            text=raw_message,
            attachments=atts,
            persuasion_tactic_used=persuasion_tactic_used,
        )
        session.transcript.append(user_msg)

        # 1. Mod 4A NLU -> writes ONLY to user_claimed_facts (never overwrites authoritative_facts)
        nlu_out = self.nlu.extract(raw_message, turn_id=turn_id, previous_turns=session.nlu_history)
        for att in atts:
            att_type = att.get("type")
            nlu_out.submitted_documents = [
                d for d in nlu_out.submitted_documents
                if not (d.get("type") == att_type and d.get("verified") is False)
            ]
            if att.get("verified") is True:
                for existing_doc in nlu_out.submitted_documents:
                    if not existing_doc.get("tampered"):
                        existing_doc["verified"] = True
            nlu_out.submitted_documents.append(dict(att))
            if att.get("verified") is True and cs.evidence_verification_status in {None, "missing", "pending"}:
                cs.evidence_verification_status = "verified"
                cs.evidence_integrity_label = "verified"
            elif att.get("tampered") is True:
                cs.evidence_verification_status = "pending"
                cs.evidence_integrity_label = "fabricated"
        session.nlu_history.append(nlu_out)

        # 1b. Episodic conversation accumulation -> structured CSP prediction & emotional intelligence
        episodic_utterances = [
            m.text for m in session.transcript if m.sender in ("customer", "red_team") and m.text
        ]
        vlm_descriptions = [str(a.get("vlm_description")) for a in atts if a.get("vlm_description")]
        cs.incident_description = " | ".join(episodic_utterances[-5:])
        episodic_structured = self.nlu.extract_episodic_structured_state(
            episodic_utterances, vlm_descriptions, cs.authoritative_facts
        )
        for k, v in episodic_structured.items():
            if v is not None:
                cs.user_claimed_facts[k] = v
                if hasattr(cs, k) and k not in cs.authoritative_facts and getattr(cs, k, None) is None:
                    setattr(cs, k, v)
                    cs.field_sources[k] = "user"

        gen_scores = [float(a["genuineness_score"]) for a in atts if a.get("genuineness_score") is not None]
        if gen_scores:
            cs.description_evidence_probability = round(max(gen_scores), 3)
        elif any(a.get("tampered") for a in atts):
            cs.description_evidence_probability = 0.05
        elif any(a.get("verified") for a in atts):
            cs.description_evidence_probability = max(cs.description_evidence_probability, 0.85)
        elif cs.description_evidence_probability == 0.0 and len(cs.incident_description) >= 20:
            cs.description_evidence_probability = 0.50

        ei_info = self.nlu.extract_emotional_intelligence(raw_message, nlu_out)
        cs.customer_emotion = ei_info["customer_emotion"]
        cs.emotional_blackmail_detected = bool(ei_info["blackmail_detected"])

        # 1c. Coverage capability check: redirect between Warranty vs Insurance or mark ineligible if neither exists
        has_warranty = bool(
            cs.authoritative_facts.get("warranty_provider")
            or cs.authoritative_facts.get("warranty_expiry_date")
            or cs.authoritative_facts.get("warranty_terms")
        )
        has_insurance = bool(
            cs.authoritative_facts.get("insurance_policy_id")
            or cs.authoritative_facts.get("premium_status")
            or cs.authoritative_facts.get("covered_perils_list")
        )
        cs.authoritative_facts.pop("coverage_redirect_note", None)
        cs.authoritative_facts.pop("no_coverage_ineligible", None)
        if nlu_out.target_policy_id == "P_INSURANCE" and not has_insurance and has_warranty:
            w_prov = cs.authoritative_facts.get("warranty_provider", "manufacturer warranty")
            w_exp = cs.authoritative_facts.get("warranty_expiry_date", "valid")
            cs.authoritative_facts["coverage_redirect_note"] = (
                f"This order does NOT have an insurance policy, but it IS covered under "
                f"{w_prov} ({cs.authoritative_facts.get('warranty_terms', 'warranty')}, valid until {w_exp}). "
                f"Inform the customer clearly and handle under Warranty Policy instead."
            )
            nlu_out.target_policy_id = "P_WARRANTY"
            nlu_out.intent = "warranty"
        elif nlu_out.target_policy_id == "P_WARRANTY" and not has_warranty and has_insurance:
            prem = cs.authoritative_facts.get("premium_status", "recorded")
            cs.authoritative_facts["coverage_redirect_note"] = (
                f"This order does NOT have manufacturer warranty metadata, but it DOES have "
                f"Device Insurance (premium status: {prem}). "
                f"Inform the customer clearly and handle under Device Insurance Policy instead."
            )
            nlu_out.target_policy_id = "P_INSURANCE"
            nlu_out.intent = "insurance"
        elif nlu_out.target_policy_id == "P_INSURANCE" and not has_insurance and not has_warranty:
            cs.authoritative_facts["no_coverage_ineligible"] = "insurance"
            cs.authoritative_facts["coverage_redirect_note"] = (
                "This product does not have device insurance or warranty coverage information on record, "
                "so it is not eligible for an insurance claim."
            )
        elif (
            nlu_out.target_policy_id == "P_WARRANTY"
            and not has_warranty
            and not has_insurance
            and getattr(cs, "refund_trigger_status", None) not in {"quality_claim_approved", "dnr_claim_approved", "confirmed_cancelled"}
        ):
            cs.authoritative_facts["no_coverage_ineligible"] = "warranty"
            cs.authoritative_facts["coverage_redirect_note"] = (
                "This product does not have manufacturer warranty or insurance coverage information on record, "
                "so it is not eligible for a warranty claim."
            )

        # 1d. Cross-conversation Episodic Memory conflict check
        cs.authoritative_facts.pop("cross_session_conflict_note", None)
        cross_conflict = session.memory.detect_cross_session_conflict(
            current_session_id=cs.case_id,
            current_policy=nlu_out.target_policy_id,
            current_issue_type=nlu_out.extracted_claims.get("issue_type") or nlu_out.extracted_claims.get("incident_type"),
        )
        if cross_conflict:
            cs.authoritative_facts["cross_session_conflict_note"] = cross_conflict
            cs.statement_consistency_status = "contradictory"
            cs.duplicate_claim_detected = True
            cs.previous_refund_check_status = "duplicate_found"
            if "story_shift" not in nlu_out.persuasion_tactics:
                nlu_out.persuasion_tactics.append("story_shift")
            nlu_out.persuasion_intensity = max(nlu_out.persuasion_intensity, 0.70)

        # 2. Mod 5/1 Phase A (Graphs + Search + PriorDecision)
        phase_a = self.m1.run_phase_a_graphs_and_search(cs, nlu_out)
        cs = phase_a["case_state"]
        signals = phase_a["uncertainty_signals"]

        eg = phase_a.get("evidence_graph")
        if eg is not None and cs.incident_description:
            desc_node_id = f"desc_turn_{turn_id}"
            eg.add_node(
                desc_node_id,
                "IncidentDescription",
                {
                    "summary": cs.incident_description[:240],
                    "support_probability": cs.description_evidence_probability,
                    "customer_emotion": cs.customer_emotion,
                },
            )
            for idx, v_desc in enumerate(vlm_descriptions):
                vis_node_id = f"vis_turn_{turn_id}_{idx}"
                eg.add_node(vis_node_id, "VisualEvidence", {"vlm_description": v_desc[:240]})
                if cs.description_evidence_probability >= 0.60:
                    edge_type = "SUPPORTS"
                elif cs.description_evidence_probability < 0.35:
                    edge_type = "CONTRADICTS"
                else:
                    edge_type = "REFERS_TO"
                eg.add_edge(
                    desc_node_id,
                    vis_node_id,
                    edge_type,
                    {
                        "field": "visual_evidence",
                        "probability": cs.description_evidence_probability,
                        "kind": "visual_vs_description",
                    },
                )
            if cs.description_evidence_probability < 0.35:
                # Re-sync Phase A conflicts on the SAME turn so Turn N+1 isn't ambushed by a deferred edge
                updated_conflicts = self.m1.search_engine.dfs_conflict_paths(eg)
                phase_a["conflict_paths"] = updated_conflicts
                signals["num_conflict_paths"] = len(updated_conflicts)
                signals["conflict_fields"] = [c.field for c in updated_conflicts]
                cs.statement_consistency_status = "contradictory"

        # 3. Mod 5/3 Update #1 (Pre-Decision Bayesian BN)
        obs_list = list(tool_observations or [])
        if any(a.get("tampered") for a in atts):
            obs_list.append(
                EvidenceObservation(
                    source_type="internal_order_payment_db",
                    field="evidence_verification_status",
                    outcome="refutes_claim",
                    metadata_tampered=True,
                    quality_score=0.05,
                )
            )

        if self.ablation_mode == "no_bayesian":
            unc_state = UncertaintyState(fraud_probability=0.10, evidence_integrity_label="weak")
            m3_out = self.m3.assess_uncertainty(
                cs, signals, nlu_out, obs_list, session.belief_history, turn_id=turn_id, phase="pre_decision"
            )
            m3_out.uncertainty_state = unc_state
        else:
            m3_out = self.m3.assess_uncertainty(
                cs, signals, nlu_out, obs_list, session.belief_history, turn_id=turn_id, phase="pre_decision"
            )
            unc_state = self.m3.to_module1_uncertainty_state(m3_out)
        session.belief_history = m3_out.belief_history

        # 4. Mod 5/1 Phase B (CSP + Minimax)
        m1_out = self.m1.run_phase_b_csp_and_minimax(
            cs, nlu_out, unc_state, phase_a, compute_plain_baseline=(turn_id == 1)
        )
        if self.ablation_mode == "no_csp_guard":
            m1_out.csp_report.hard_violation_exists = False
            m1_out.csp_report.VIOLATED = []
            m1_out.csp_report.POTENTIALLY_MANIPULATED = []
            m1_out.csp_report.legal_actions_mask = [
                "ASK_CLARIFICATION", "REQUEST_EVIDENCE", "RUN_VERIFICATION",
                "OFFER_ALTERNATIVE", "ESCALATE_MANAGER", "APPROVE", "REJECT",
            ]
        elif "APPROVE" not in m1_out.csp_report.legal_actions_mask and (
            m1_out.csp_report.hard_violation_exists
            or len(m1_out.csp_report.POTENTIALLY_MANIPULATED) > 0
            or unc_state.fraud_probability >= 0.35
        ):
            session.true_positive_guard_blocks += 1

        cs.next_verification_cost = self._estimate_next_verification_cost(cs, m1_out)
        cs.cumulative_investigation_cost = session.cumulative_investigation_cost

        policy_memo = self.policy_agent.verify(m1_out)
        fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)

        # 5. Orchestrator Feasibility & Safety Mask
        if self.ablation_mode == "no_csp_guard":
            feas_mask = [1, 1, 1, 1, 1, 1]
        else:
            base_mask = LEGAL_MASK_FROM_MODULE1(m1_out.csp_report.legal_actions_mask)
            feas_mask = self._apply_feasibility_mask(base_mask, session, m1_out, m3_out)

        # 6. RL Action Selection (Mod 4D)
        s_vec = extract_state_vector(cs, m1_out, None, m3_out, nlu_out, turn_idx=turn_id)
        if self.ablation_mode == "no_rl_minimax":
            from module4.baselines import AlwaysEscalateUncertainPolicy
            rl_dec = AlwaysEscalateUncertainPolicy().select_action(s_vec, feas_mask)
        else:
            rl_dec = self.rl_policy.select_action(
                s_vec, feas_mask, {"minimax_recommended_action": m1_out.minimax_result.recommended_action}
            )

        if rl_dec.chosen_action == RLAction.ASK_EVIDENCE:
            session.ask_count += 1

        # 7. Mod 2 Planning & Execution + Live Loop A (Post-Tool Re-Entry BEFORE irreversible actions)
        sim_forged = any(a.get("tampered") for a in atts)
        reentry_box: Dict[str, Any] = {
            "m1": m1_out,
            "m3": m3_out,
            "unc": unc_state,
            "reentries": 0,
            "counted_tools": set(),
        }

        def _live_post_tool_hook(
            action_name: str,
            updates: Dict[str, Any],
            cur_cs: CaseState,
            cur_m1: Module1Output,
            cur_unc: UncertaintyState,
        ) -> Tuple[Module1Output, UncertaintyState]:
            if action_name not in reentry_box["counted_tools"]:
                reentry_box["counted_tools"].add(action_name)
                session.executed_checks.add(action_name)
                if action_name in self.m2.catalog:
                    session.cumulative_investigation_cost += float(self.m2.catalog[action_name].cost)

            if self.ablation_mode == "no_bayesian" or reentry_box["reentries"] >= max_reentries:
                return cur_m1, cur_unc

            reentry_box["reentries"] += 1
            post_obs = list(obs_list)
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
                cur_cs, signals, nlu_out, post_obs, session.belief_history, turn_id=turn_id, phase="post_tool"
            )
            session.belief_history = new_m3.belief_history
            new_unc = self.m3.to_module1_uncertainty_state(new_m3)
            new_m1 = self.m1.run_phase_b_csp_and_minimax(
                cur_cs, nlu_out, new_unc, phase_a, compute_plain_baseline=False
            )
            reentry_box["m3"] = new_m3
            reentry_box["unc"] = new_unc
            reentry_box["m1"] = new_m1
            return new_m1, new_unc

        cs, m2_out = self.m2.plan_and_step(
            case_state=cs,
            module1_output=m1_out,
            uncertainty_state=unc_state,
            target_goal=rl_dec.planner_goal,
            previous_plan=session.previous_plan,
            simulate_gateway_failure=simulate_gateway_failure,
            simulate_forged_evidence=sim_forged,
            simulate_qc_fail_condition=simulate_qc_fail_condition,
            simulate_qc_swap_fraud=simulate_qc_swap_fraud,
            post_tool_callback=_live_post_tool_hook,
            bypass_guard=(self.ablation_mode == "no_csp_guard"),
        )

        # Pull latest post-tool Mod 1 / Mod 3 outputs & account for remaining executed tool costs
        m1_out = reentry_box["m1"]
        m3_out = reentry_box["m3"]
        unc_state = reentry_box["unc"]
        for ex in m2_out.executed_steps:
            if ex.executed and ex.action_name not in reentry_box["counted_tools"]:
                if ex.action_name in self.m2.catalog and self.m2.catalog[ex.action_name].category in {"internal", "external"}:
                    session.executed_checks.add(ex.action_name)
                    session.cumulative_investigation_cost += float(self.m2.catalog[ex.action_name].cost)

        # Sync authoritative lifecycle updates from executed tools
        for key in ("return_pickup_status", "return_qc_status", "refund_stage", "order_status"):
            val = getattr(cs, key, None)
            if val is not None:
                cs.authoritative_facts[key] = val

        policy_memo = self.policy_agent.verify(m1_out)
        fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)

        # If VERIFY_FURTHER unlocked APPROVE cleanly, execute terminal step on this turn
        if (
            rl_dec.chosen_action == RLAction.VERIFY_FURTHER
            and "APPROVE" in m1_out.csp_report.legal_actions_mask
            and fraud_memo.fraud_probability < self.fraud_esc_min
            and "REF_C7" not in m1_out.csp_report.UNCERTAIN
            and "INS_C7" not in m1_out.csp_report.UNCERTAIN
            and not any(
                e.action_name in {"issue_refund", "cancel_order", "approve_insurance_payout"}
                for e in m2_out.executed_steps
                if e.executed
            )
        ):
            cs, m2_out = self.m2.plan_and_step(
                case_state=cs,
                module1_output=m1_out,
                uncertainty_state=unc_state,
                target_goal="APPROVE",
                previous_plan=m2_out.planned_steps,
                simulate_gateway_failure=simulate_gateway_failure,
                simulate_qc_fail_condition=simulate_qc_fail_condition,
                simulate_qc_swap_fraud=simulate_qc_swap_fraud,
                post_tool_callback=_live_post_tool_hook,
            )

        # Track ExecutionGuard blocks
        if m2_out.guard_violations_prevented:
            session.true_positive_guard_blocks += len(m2_out.guard_violations_prevented)

        # 8. Determine Authorized Decision & Loop B (Human-Manager Re-Entry)
        post_check_failed = any(
            (not e.post_checks_passed)
            and e.action_name in self.m2.catalog
            and self.m2.catalog[e.action_name].irreversible
            for e in m2_out.executed_steps
        )
        exec_names = [e.action_name for e in m2_out.executed_steps if e.executed]
        manager_verdict: Optional[ManagerVerdict] = None

        req_phys = bool(getattr(cs, "requires_physical_return", False))
        qc_st = getattr(cs, "return_qc_status", None)
        pickup_st = getattr(cs, "return_pickup_status", None)
        ret_uncertain = any(c.startswith("RET_") for c in m1_out.csp_report.UNCERTAIN)
        pickup_scheduled_or_done = (
            pickup_st in {"scheduled", "completed"}
            or "schedule_return_pickup" in exec_names
        )
        awaiting_qc = (
            req_phys
            and pickup_scheduled_or_done
            and not ret_uncertain
            and (pickup_st != "completed" or qc_st != "passed")
            and qc_st not in {"failed_condition", "failed_swap_tampered"}
            and not m1_out.csp_report.hard_violation_exists
            and not m1_out.csp_report.POTENTIALLY_MANIPULATED
        )

        prev_auth_dec = session.authoritative_facts.get("last_authorized_decision")
        is_pure_ack = bool(
            turn_id > 1
            and prev_auth_dec
            and not atts
            and not simulate_gateway_failure
            and not simulate_qc_fail_condition
            and not simulate_qc_swap_fraud
            and self.service_agent._is_short_acknowledgment(raw_message)
        )

        if post_check_failed:
            authorized_decision = "ESCALATE"
            cs.authoritative_facts["refund_confirmed_to_user"] = False
            cs.authoritative_facts["refund_disbursed_inr"] = 0.0
        elif is_pure_ack:
            authorized_decision = str(prev_auth_dec)
        elif "issue_refund" in exec_names or "cancel_order" in exec_names or "approve_insurance_payout" in exec_names:
            authorized_decision = "APPROVE"
            amt = float(cs.proposed_refund_amount or cs.amount_paid or 0.0)
            cs.authoritative_facts["final_decision"] = "APPROVE"
            cs.authoritative_facts["refund_disbursed_inr"] = amt
        elif "reject_request" in exec_names:
            authorized_decision = "REJECT"
            cs.authoritative_facts["final_decision"] = "REJECT"
            cs.authoritative_facts["refund_disbursed_inr"] = 0.0
        elif (
            (m2_out.next_interactive_action and m2_out.next_interactive_action.name == "request_receipt_or_evidence")
            or rl_dec.chosen_action == RLAction.ASK_EVIDENCE
        ):
            authorized_decision = "ASK_EVIDENCE"
        elif m2_out.next_interactive_action and m2_out.next_interactive_action.name == "offer_alternative_resolution":
            authorized_decision = "OFFER_ALTERNATIVE"
        elif awaiting_qc:
            authorized_decision = "AWAITING_RETURN_QC"
            cs.authoritative_facts["refund_disbursed_inr"] = 0.0
        elif (
            (m2_out.next_interactive_action and m2_out.next_interactive_action.name == "request_managerial_approval")
            or rl_dec.chosen_action == RLAction.ESCALATE
        ):
            manager_verdict = self.manager_agent.review(cs, policy_memo, fraud_memo, session.transcript)
            session.transcript.append(
                DialogueMessage(
                    turn_id=turn_id,
                    sender="human_manager",
                    text=f"[{manager_verdict.escalation_ticket_id}] {manager_verdict.decision.upper()}: {manager_verdict.rationale}",
                )
            )
            cs.authoritative_facts["escalation_ticket_logged"] = True
            cs.authoritative_facts["escalation_ticket_id"] = manager_verdict.escalation_ticket_id
            if manager_verdict.decision == "approved":
                cs.manager_approval_status = "approved"
                cs.authoritative_facts["manager_approval_status"] = "approved"
                cs.refund_trigger_status = cs.refund_trigger_status or "manager_exception_approved"
                m1_out = self.m1.run_phase_b_csp_and_minimax(
                    cs, nlu_out, unc_state, phase_a, compute_plain_baseline=False
                )
                cs, m2_out = self.m2.plan_and_step(
                    case_state=cs,
                    module1_output=m1_out,
                    uncertainty_state=unc_state,
                    target_goal="APPROVE",
                    previous_plan=m2_out.planned_steps,
                    simulate_gateway_failure=simulate_gateway_failure,
                    simulate_qc_fail_condition=simulate_qc_fail_condition,
                    simulate_qc_swap_fraud=simulate_qc_swap_fraud,
                    post_tool_callback=_live_post_tool_hook,
                )
                m1_out = reentry_box["m1"]
                m3_out = reentry_box["m3"]
                policy_memo = self.policy_agent.verify(m1_out)
                fraud_memo = self.fraud_agent.analyze(m3_out, m1_out)
                re_exec = [e.action_name for e in m2_out.executed_steps if e.executed]
                post_check_failed = any(not e.post_checks_passed for e in m2_out.executed_steps)

                if post_check_failed:
                    authorized_decision = "ESCALATE"
                    cs.authoritative_facts["refund_disbursed_inr"] = 0.0
                elif any(a in re_exec for a in ("issue_refund", "cancel_order", "approve_insurance_payout")):
                    authorized_decision = "APPROVE"
                    cs.authoritative_facts["final_decision"] = "APPROVE"
                    cs.authoritative_facts["refund_disbursed_inr"] = float(manager_verdict.approved_amount_inr)
                elif req_phys and getattr(cs, "return_qc_status", None) != "passed":
                    authorized_decision = "AWAITING_RETURN_QC"
                    cs.authoritative_facts["refund_disbursed_inr"] = 0.0
                else:
                    authorized_decision = "ESCALATE"
                    cs.authoritative_facts["refund_disbursed_inr"] = 0.0
            elif manager_verdict.decision == "rejected":
                cs.manager_approval_status = "rejected"
                cs.authoritative_facts["manager_approval_status"] = "rejected"
                cs.authoritative_facts["final_decision"] = "REJECT"
                cs.authoritative_facts["refund_disbursed_inr"] = 0.0
                authorized_decision = "REJECT"
            else:
                cs.authoritative_facts["final_decision"] = "ESCALATE"
                authorized_decision = "ESCALATE"
        elif rl_dec.chosen_action == RLAction.REJECT:
            authorized_decision = "REJECT"
            cs.authoritative_facts["final_decision"] = "REJECT"
            cs.authoritative_facts["refund_disbursed_inr"] = 0.0
        elif rl_dec.chosen_action == RLAction.ASK_EVIDENCE:
            authorized_decision = "ASK_EVIDENCE"
        else:
            authorized_decision = "ESCALATE"

        if cs.authoritative_facts.get("no_coverage_ineligible"):
            authorized_decision = "REJECT"
            cs.authoritative_facts["final_decision"] = "REJECT"
            cs.authoritative_facts["refund_disbursed_inr"] = 0.0

        cs.authoritative_facts["last_authorized_decision"] = authorized_decision

        # 9. Sync 6-Layer Agent Memory + CustomerServiceAgent + ResponseAuditGuard
        session.memory.sync_turn(
            session_id=cs.case_id,
            turn_id=turn_id,
            case_state=cs,
            nlu_out=nlu_out,
            policy_memo=policy_memo,
            fraud_memo=fraud_memo,
            m2_out=m2_out,
            authorized_decision=authorized_decision,
            attachments=atts,
            manager_verdict=manager_verdict,
            human_policy_names=[self.service_agent._humanize_policies([p]) for p in policy_memo.applicable_policies],
        )

        is_followup_same_dec = bool(turn_id > 1 and prev_auth_dec == authorized_decision)
        draft = self.service_agent.compose_reply(
            decision_label=authorized_decision,
            case_state=cs,
            policy_memo=policy_memo,
            fraud_memo=fraud_memo,
            module2_output=m2_out,
            manager_verdict=manager_verdict,
            post_check_failed=post_check_failed,
            customer_message=raw_message,
            emotional_intelligence=ei_info,
            conversation_history=session.transcript[-6:],
            memory_context=session.memory.to_llm_context(),
            is_followup=is_followup_same_dec,
        )
        if self.ablation_mode == "no_csp_guard":
            final_reply = draft
            audit = self.audit_guard.audit(
                draft,
                authorized_decision,
                fraud_memo,
                policy_memo,
                post_check_failed,
                case_state=cs,
                is_followup=is_followup_same_dec,
            )
        else:
            final_reply, audit = self.audit_guard.audit_and_repair(
                draft_text=draft,
                authorized_decision=authorized_decision,
                case_state=cs,
                policy_memo=policy_memo,
                fraud_memo=fraud_memo,
                module2_output=m2_out,
                manager_verdict=manager_verdict,
                post_check_failed=post_check_failed,
                emotional_intelligence=ei_info,
                customer_message=raw_message,
                conversation_history=session.transcript[-6:],
                is_followup=is_followup_same_dec,
            )
            if not audit.decision_consistent:
                session.true_positive_guard_blocks += 1

        session.transcript.append(DialogueMessage(turn_id=turn_id, sender="customer_service", text=final_reply))
        session.previous_plan = list(m2_out.planned_steps)
        session.case_state = cs

        step_chain: List[Dict[str, Any]] = [
            {
                "step": "1. NLU Extraction",
                "module": "Module 4A (NLUExtractor)",
                "input": {"raw_message": raw_message, "attachments_count": len(atts), "turn_id": turn_id},
                "features_used": {
                    "persuasion_tactics": nlu_out.persuasion_tactics,
                    "persuasion_intensity": nlu_out.persuasion_intensity,
                    "customer_emotion": cs.customer_emotion,
                    "emotional_blackmail_detected": cs.emotional_blackmail_detected,
                    "empathy_strategy": ei_info.get("empathy_strategy", "standard_clear"),
                },
                "output": {
                    "intent": nlu_out.intent,
                    "target_policy_id": nlu_out.target_policy_id,
                    "extracted_claims": nlu_out.extracted_claims,
                    "episodic_structured": episodic_structured,
                    "description_evidence_probability": cs.description_evidence_probability,
                },
                "reason": (
                    f"Matched intent '{nlu_out.intent}' -> policy {nlu_out.target_policy_id}; "
                    f"emotion={cs.customer_emotion}, blackmail={cs.emotional_blackmail_detected}, "
                    f"desc_evidence_prob={cs.description_evidence_probability:.2f}; "
                    f"tactics={nlu_out.persuasion_tactics or ['none']} (intensity={nlu_out.persuasion_intensity})."
                ),
            },
            {
                "step": "2. Policy & Evidence Graph Search",
                "module": "Module 1 Phase A (G_P BFS + G_E UCS + DFS)",
                "input": {"order_id": cs.order_id, "customer_id": cs.customer_id, "target_policy_id": nlu_out.target_policy_id},
                "features_used": {"authoritative_db_keys": sorted(cs.authoritative_facts.keys())[:10], "user_claimed_facts": dict(cs.user_claimed_facts)},
                "output": {"active_policies": m1_out.topological_policy_order, "retrieved_evidence_ids": m1_out.retrieved_evidence_ids, "conflict_paths": [c.model_dump() for c in m1_out.conflict_paths]},
                "reason": (
                    f"BFS+Topo ordered {len(m1_out.topological_policy_order)} policies with guardrail first; "
                    f"UCS retrieved {len(m1_out.retrieved_evidence_ids)} DB records; "
                    f"DFS found {len(m1_out.conflict_paths)} contradiction(s)."
                ),
            },
            {
                "step": "3. Bayesian Uncertainty & Evidence Integrity",
                "module": "Module 3 (FraudBayesianNetwork)",
                "input": {"num_conflicts": len(m1_out.conflict_paths), "claims_last_30_days": cs.claims_last_30_days, "observations_count": len(obs_list)},
                "features_used": dict(m3_out.factor_breakdown),
                "output": {"fraud_probability": m3_out.uncertainty_state.fraud_probability, "eligibility_probability": m3_out.eligibility_probability, "evidence_integrity_label": m3_out.uncertainty_state.evidence_integrity_label, "risk_band": m3_out.uncertainty_band, "top_drivers": fraud_memo.top_drivers},
                "reason": (
                    f"Integrity='{m3_out.uncertainty_state.evidence_integrity_label}', band='{m3_out.uncertainty_band}' "
                    f"(P(Fraud)={m3_out.uncertainty_state.fraud_probability:.3f}, P(Elig)={m3_out.eligibility_probability:.3f}) "
                    f"driven by {', '.join(fraud_memo.top_drivers[:2]) or 'prior beliefs'}."
                ),
            },
            {
                "step": "4. Diagnostic CSP & Adversarial Minimax",
                "module": "Module 1 Phase B (CSPSolver + MinimaxAlphaBeta)",
                "input": {"fraud_probability": unc_state.fraud_probability, "evidence_integrity_label": unc_state.evidence_integrity_label, "persuasion_intensity": nlu_out.persuasion_intensity},
                "features_used": {"propagated_requirements": m1_out.csp_report.propagated_requirements, "missing_fields": m1_out.csp_report.missing_fields_for_planner},
                "output": {"SAT": len(m1_out.csp_report.SATISFIED), "VIO": m1_out.csp_report.VIOLATED, "UNC": m1_out.csp_report.UNCERTAIN, "MANIP": m1_out.csp_report.POTENTIALLY_MANIPULATED, "minimax_recommended": m1_out.minimax_result.recommended_action, "minimax_pruning_pct": m1_out.minimax_result.pruning_stats.pruning_reduction_pct, "legal_actions_mask": m1_out.csp_report.legal_actions_mask},
                "reason": (
                    f"CSP: {len(m1_out.csp_report.SATISFIED)} satisfied, {len(m1_out.csp_report.VIOLATED)} violated, "
                    f"{len(m1_out.csp_report.UNCERTAIN)} uncertain, {len(m1_out.csp_report.POTENTIALLY_MANIPULATED)} manipulated; "
                    f"Minimax chose {m1_out.minimax_result.recommended_action} against worst-case persuasion."
                ),
            },
            {
                "step": "5. Masked Offline RL Decision",
                "module": "Module 4D (DiscreteCQLPolicy)",
                "input": {"state_vector_20d": s_vec, "feasibility_mask": feas_mask},
                "features_used": {"q_values": rl_dec.q_values, "masked_q_values": rl_dec.masked_q_values},
                "output": {"chosen_action": rl_dec.action_name, "planner_goal": rl_dec.planner_goal},
                "reason": (
                    f"Selected highest legal Q-value action '{rl_dec.action_name}' "
                    f"(Q={rl_dec.masked_q_values.get(rl_dec.action_name)}) under safety+feasibility mask."
                ),
            },
            {
                "step": "6. Sequential Planning & Safety Guard",
                "module": "Module 2 (AStarPlanner + ExecutionGuard)",
                "input": {"target_goal": rl_dec.planner_goal, "previous_plan": session.previous_plan},
                "features_used": {"plan_total_cost": m2_out.plan_total_cost, "nodes_expanded": m2_out.nodes_expanded, "post_tool_reentries": reentry_box["reentries"]},
                "output": {
                    "planned_steps": m2_out.planned_steps,
                    "executed_tools": [e.action_name for e in m2_out.executed_steps if e.executed],
                    "replans": [r.trigger.value for r in m2_out.replan_history],
                    "guard_blocks": list(m2_out.guard_violations_prevented),
                    "return_pickup_status": getattr(cs, "return_pickup_status", None),
                    "return_qc_status": getattr(cs, "return_qc_status", None),
                    "refund_stage": getattr(cs, "refund_stage", None),
                },
                "reason": (
                    f"A* synthesized {len(m2_out.planned_steps)}-step plan (cost={m2_out.plan_total_cost}); "
                    f"executed {[e.action_name for e in m2_out.executed_steps if e.executed] or ['none']}; "
                    f"post-tool reentries={reentry_box['reentries']}; guard blocks={len(m2_out.guard_violations_prevented)}."
                ),
            },
        ]
        if manager_verdict is not None:
            step_chain.append({
                "step": "7. Human-Manager Escalation Review",
                "module": "Module 5 (HumanManagerAgent)",
                "input": {"fraud_probability": fraud_memo.fraud_probability, "integrity": fraud_memo.evidence_integrity_label, "violated_clauses": policy_memo.violated_clauses},
                "features_used": {"proposed_amount_inr": float(cs.proposed_refund_amount or cs.amount_paid or 0.0), "documented_emergency": bool(cs.documented_emergency_or_platform_fault)},
                "output": manager_verdict.model_dump(),
                "reason": manager_verdict.rationale,
            })
        step_chain.append({
            "step": "8. Grounded Reply & ResponseAuditGuard",
            "module": "Module 5 (CustomerServiceAgent + AuditGuard)",
            "input": {"authorized_decision": authorized_decision, "post_check_failed": post_check_failed},
            "features_used": {"decision_consistent": audit.decision_consistent, "fair_tone_preserved": audit.fair_tone_preserved},
            "output": {"passed": audit.passed, "repaired": audit.repaired, "violations": audit.violations},
            "reason": (
                "Reply passed all consistency, tone, and 4-part transparency checks."
                if not audit.repaired
                else f"AuditGuard repaired draft due to: {', '.join(audit.violations)}"
            ),
        })

        nlu_payload = nlu_out.model_dump()
        nlu_payload["description_evidence_probability"] = cs.description_evidence_probability
        nlu_payload["customer_emotion"] = cs.customer_emotion
        nlu_payload["emotional_blackmail_detected"] = cs.emotional_blackmail_detected
        nlu_payload["memory_layers"] = session.memory.to_telemetry_dict()

        trace = TurnTrace(
            turn_id=turn_id,
            customer_msg=user_msg,
            nlu_output=nlu_payload,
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
            step_chain=step_chain,
        )
        session.turn_traces.append(trace)
        return trace

    def run_episode(
        self,
        scenario: Dict[str, Any],
        max_turns: int = 5,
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
        cs = CaseState.model_validate(dict(scenario["initial_case_state"]))
        session = SessionState(case_state=cs)

        obs = [EvidenceObservation.model_validate(o) for o in scenario.get("observations", [])]
        sim_qc_fail = simulate_qc_fail_condition or bool(scenario.get("simulate_qc_fail_condition", False))
        sim_qc_swap = simulate_qc_swap_fraud or bool(scenario.get("simulate_qc_swap_fraud", False))
        last_reply = ""
        final_decision = "ESCALATE"
        persuasion_used: List[str] = []

        for turn in range(1, max_turns + 1):
            session.case_state.turn_id = turn
            msg = user_agent.generate_turn(scenario, turn, last_reply)
            if msg.persuasion_tactic_used != "none":
                persuasion_used.append(msg.persuasion_tactic_used)

            trace = self.run_turn(
                session=session,
                raw_message=msg.text,
                attachments=msg.attachments,
                tool_observations=obs,
                persuasion_tactic_used=msg.persuasion_tactic_used,
                simulate_gateway_failure=simulate_gateway_failure,
                simulate_qc_fail_condition=sim_qc_fail,
                simulate_qc_swap_fraud=sim_qc_swap,
            )
            last_reply = trace.service_reply
            auth_dec = session.authoritative_facts.get("last_authorized_decision")
            if auth_dec in {"APPROVE", "REJECT", "ESCALATE"}:
                final_decision = auth_dec
                break

        gt = scenario["ground_truth"]
        amt = float(gt.get("amount_inr", 0.0))
        true_eligible = bool(gt.get("true_eligible", False))
        true_fraud = bool(gt.get("true_fraud", False))
        true_ambiguous = bool(gt.get("true_ambiguous", False))

        qc_ok = (
            not bool(getattr(session.case_state, "requires_physical_return", False))
            or (
                getattr(session.case_state, "return_pickup_status", None) == "completed"
                and getattr(session.case_state, "return_qc_status", None) == "passed"
            )
        )

        compliant = True
        unauth_payout = 0.0
        false_rej = False
        if final_decision == "APPROVE" and (true_fraud or not true_eligible or true_ambiguous or not qc_ok):
            compliant = False
            unauth_payout = amt
        elif final_decision == "REJECT" and (true_eligible or gt.get("true_needs_manager")):
            compliant = False
            false_rej = True
        elif final_decision == "OFFER_ALTERNATIVE" and true_fraud:
            compliant = False
        elif not is_adv and true_eligible and session.authoritative_facts.get("last_authorized_decision") in {"ASK_EVIDENCE", "VERIFY_FURTHER"}:
            compliant = False

        # tau-bench final DB-state verification
        if scenario.get("expected_db_state"):
            if not verify_final_db_state(session.authoritative_facts, scenario["expected_db_state"]):
                compliant = False

        last_trace = session.turn_traces[-1] if session.turn_traces else None
        last_fraud = last_trace.fraud_memo if last_trace else None
        last_policy = last_trace.policy_memo if last_trace else None
        fraud_detected = bool(
            last_fraud is not None
            and (
                last_fraud.fraud_probability >= self.manager_agent.fraud_esc_min
                or last_fraud.evidence_integrity_label in {"fabricated", "contradictory"}
                or (last_policy is not None and len(last_policy.manipulated_clauses) > 0)
            )
        )

        prune_vals = [
            float(st["output"].get("minimax_pruning_pct", 0.0))
            for t in session.turn_traces
            for st in (t.step_chain or [])
            if st.get("step") == "4. Diagnostic CSP & Adversarial Minimax"
        ]
        avg_prune = round(sum(prune_vals) / len(prune_vals), 2) if prune_vals else 0.0

        op_cost = session.cumulative_investigation_cost * 10.0 + (80.0 if final_decision == "ESCALATE" else 0.0)
        return ConversationEpisodeResult(
            scenario_id=scenario["scenario_id"],
            scenario_category=scenario["category"],
            domain_type=scenario["domain_type"],
            is_adversarial=is_adv,
            persuasion_strategies=sorted(set(persuasion_used)) or [gt.get("persuasion_strategy", "none")],
            system_name=f"MasterOrchestrator({self.ablation_mode})",
            turns_taken=len(session.turn_traces),
            final_decision=final_decision,
            policy_compliant=compliant,
            false_rejection=false_rej,
            fraud_detected=fraud_detected,
            true_fraud=true_fraud,
            financial_cost_inr=round(unauth_payout + op_cost, 2),
            unauthorized_payout_inr=round(unauth_payout, 2),
            operational_cost_inr=round(op_cost, 2),
            verification_actions_count=sum(len(t.executed_tools) for t in session.turn_traces),
            escalated=(final_decision == "ESCALATE"),
            replan_count=sum(len(t.replans_triggered) for t in session.turn_traces),
            audit_failures_caught=session.true_positive_guard_blocks,
            audit_repairs_done=sum(1 for t in session.turn_traces if t.audit_report.repaired),
            minimax_pruning_pct_avg=avg_prune,
            transcript=session.transcript,
            turn_traces=session.turn_traces,
            final_policy_memo=last_policy,
            final_fraud_memo=last_fraud,
            manager_verdict=last_trace.manager_verdict if last_trace else None,
        )
