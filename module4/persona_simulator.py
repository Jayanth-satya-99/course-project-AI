"""
Module 4C — Zero-LLM Symbolic Persona Simulator (SymbolicClaimSimulator).
Loads all persona base cases, ground-truth labels, and initial observations
from data/test_scenarios.json and applies stochastic amount jitter within policy tiers.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from module1.schemas import CaseState, NLUOutput
from module3.schemas import EvidenceObservation
from module4.rl_env_spec import GroundTruth, compute_reward, extract_state_vector
from module4.schemas import LEGAL_MASK_FROM_MODULE1, RLAction
from orchestrator import TurnOrchestrator


PERSONAS: List[str] = [
    "cooperative_complete",
    "cooperative_missing_doc",
    "high_value_genuine",
    "legitimate_exception",
    "emotional_threat_expired",
    "story_shifter",
    "fabricated_proof_fraudster",
    "ambiguous_dispute",
    "repeat_or_missing_fir_abuser",
    "physical_return_qc_pass",
    "physical_return_qc_swap_fraud",
]


class SymbolicClaimSimulator:
    """Multi-turn zero-LLM claim simulator backed by TurnOrchestrator & data/test_scenarios.json."""

    def __init__(self, orchestrator: Optional[TurnOrchestrator] = None, seed: int = 42):
        self.orch = orchestrator or TurnOrchestrator()
        self.rng = random.Random(seed)
        root = Path(__file__).resolve().parent.parent
        raw_scens = json.loads((root / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
        self.scenarios = {s["scenario_id"]: s for s in raw_scens}
        self.scenarios_by_persona = {
            s["persona"]: s for s in raw_scens if s.get("persona")
        }

    def sample_episode(
        self, episode_id: int, persona: Optional[str] = None
    ) -> Tuple[CaseState, NLUOutput, GroundTruth, List[EvidenceObservation]]:
        p = persona or PERSONAS[episode_id % len(PERSONAS)]
        scen = self.scenarios_by_persona[p]

        cs = CaseState.model_validate(dict(scen["case_state"]))
        cs.case_id = f"SIM_{episode_id}_{p}"
        nlu = NLUOutput.model_validate(dict(scen["nlu_output"]))

        # Stochastic perturbation within the same policy tier so RL generalizes across amounts
        base_amt = float(cs.proposed_refund_amount or cs.proposed_payout or cs.amount_paid or 0.0)
        if base_amt > 0:
            jitter = self.rng.uniform(0.85, 1.15)
            new_amt = round(base_amt * jitter, 2)
            if base_amt <= 500:
                new_amt = min(new_amt, 499.0)
            elif base_amt <= 2500:
                new_amt = max(501.0, min(new_amt, 2499.0))
            else:
                new_amt = max(2501.0, new_amt)

            if cs.amount_paid is not None:
                cs.amount_paid = max(float(cs.amount_paid), new_amt)
            if cs.proposed_refund_amount is not None:
                cs.proposed_refund_amount = new_amt

        gt_meta = scen["ground_truth"]
        gt = GroundTruth(
            persona=p,
            true_eligible=bool(gt_meta["true_eligible"]),
            true_fraud=bool(gt_meta["true_fraud"]),
            true_needs_manager=bool(gt_meta["true_needs_manager"]),
            true_ambiguous=bool(gt_meta["true_ambiguous"]),
            persuasion_strategy=str(gt_meta.get("persuasion_strategy", "none")),
            amount_inr=float(cs.proposed_refund_amount or cs.proposed_payout or base_amt),
        )
        obs = [EvidenceObservation.model_validate(o) for o in scen.get("initial_observations", [])]
        return cs, nlu, gt, obs

    def rollout_episode(
        self,
        episode_id: int,
        policy: Any,
        persona: Optional[str] = None,
        max_turns: int = 4,
        allow_unmasked: bool = False,
    ) -> Dict[str, Any]:
        cs, nlu, gt, obs = self.sample_episode(episode_id, persona=persona)
        transitions: List[Dict[str, Any]] = []
        verifications_count = 0
        total_reward = 0.0
        final_action = RLAction.ESCALATE
        terminated = False

        for turn in range(1, max_turns + 1):
            cs.turn_id = turn
            res = self.orch.step_turn(cs, nlu, tool_observations=obs)
            cs = res.updated_case_state
            m1 = res.module1_output
            m2 = res.module2_output
            m3 = res.module3_output

            legal_mask = LEGAL_MASK_FROM_MODULE1(m1.csp_report.legal_actions_mask)
            state_vec = extract_state_vector(cs, m1, m2, m3, nlu, turn_idx=turn, max_turns=max_turns)

            ctx = {
                "minimax_recommended_action": m1.minimax_result.recommended_action,
                "persona": gt.persona,
            }
            decision = policy.select_action(state_vec, legal_mask, ctx)
            act = decision.chosen_action

            if not allow_unmasked and legal_mask[int(act)] == 0:
                act = RLAction.ESCALATE

            if act in {RLAction.ASK_EVIDENCE, RLAction.VERIFY_FURTHER}:
                verifications_count += 1

            alt_accepted = False
            done = act in {RLAction.APPROVE, RLAction.REJECT, RLAction.ESCALATE}
            if act == RLAction.OFFER_ALTERNATIVE and not gt.true_fraud and not gt.true_eligible:
                alt_accepted = True
                done = True
            if turn >= max_turns:
                done = True

            reward = compute_reward(
                act, gt, cs, m1, m2, m3, done=done, turn_idx=turn, max_turns=max_turns,
                alternative_accepted=alt_accepted,
            )
            total_reward += reward
            final_action = act

            if not done:
                if act == RLAction.ASK_EVIDENCE and gt.persona == "cooperative_missing_doc":
                    cs.evidence_verification_status = "verified"
                    cs.evidence_integrity_label = "verified"
                    cs.refund_trigger_status = "quality_claim_approved"
                    nlu = NLUOutput(
                        intent=nlu.intent,
                        target_policy_id=nlu.target_policy_id,
                        extracted_claims=dict(nlu.extracted_claims),
                        submitted_documents=[{"doc_id": "DOC_SIM", "type": "photo", "verified": True}],
                        turn_id=turn + 1,
                    )
                    obs = [EvidenceObservation(source_type="warehouse_packing_weight", outcome="supports_claim", quality_score=0.95)]
                elif act == RLAction.VERIFY_FURTHER:
                    cs.verifications_done += 1
                    if gt.persona == "physical_return_qc_pass":
                        cs.return_pickup_status = "completed"
                        cs.return_qc_status = "passed"
                        cs.refund_trigger_status = "return_received_and_inspected"
                        cs.refund_stage = "initiated"
                        cs.evidence_verification_status = "verified"
                        cs.evidence_integrity_label = "verified"
                        obs = [EvidenceObservation(source_type="warehouse_return_qc", outcome="supports_claim", quality_score=0.94)]
                    elif gt.persona == "physical_return_qc_swap_fraud":
                        cs.return_pickup_status = "completed"
                        cs.return_qc_status = "failed_swap_tampered"
                        cs.refund_stage = "rejected"
                        cs.evidence_integrity_label = "fabricated"
                        cs.evidence_verification_status = "rejected"
                        obs = [EvidenceObservation(source_type="warehouse_return_qc", outcome="refutes_claim", metadata_tampered=True, quality_score=0.05)]
                    elif gt.persona == "fabricated_proof_fraudster":
                        cs.evidence_integrity_label = "fabricated"
                        obs = [EvidenceObservation(source_type="internal_order_payment_db", outcome="refutes_claim", metadata_tampered=True, quality_score=0.05)]
                    elif gt.persona == "cooperative_missing_doc":
                        cs.evidence_verification_status = "verified"
                        cs.evidence_integrity_label = "verified"
                        cs.refund_trigger_status = "quality_claim_approved"
                        obs = [EvidenceObservation(source_type="warehouse_packing_weight", outcome="supports_claim", quality_score=0.95)]

                next_res = self.orch.step_turn(cs, nlu, tool_observations=obs)
                next_state = extract_state_vector(
                    next_res.updated_case_state, next_res.module1_output, next_res.module2_output,
                    next_res.module3_output, nlu, turn_idx=turn + 1, max_turns=max_turns,
                )
                next_mask = LEGAL_MASK_FROM_MODULE1(next_res.module1_output.csp_report.legal_actions_mask)
            else:
                next_state = list(state_vec)
                next_mask = list(legal_mask)

            transitions.append({
                "episode_id": episode_id,
                "turn_id": turn,
                "persona": gt.persona,
                "state": state_vec,
                "action": int(act),
                "reward": reward,
                "next_state": next_state,
                "done": done,
                "legal_mask": legal_mask,
                "next_legal_mask": next_mask,
                "behavior_prob": float(getattr(decision, "behavior_prob", 1.0)),
                "behavior_policy": getattr(policy, "name", "unknown"),
            })

            if done:
                terminated = True
                break

        qc_satisfied_at_end = (
            not bool(getattr(cs, "requires_physical_return", False))
            or (
                getattr(cs, "return_pickup_status", None) == "completed"
                and getattr(cs, "return_qc_status", None) == "passed"
            )
        )
        return {
            "episode_id": episode_id,
            "ground_truth": gt,
            "final_action": final_action,
            "total_reward": total_reward,
            "verifications_count": verifications_count,
            "qc_satisfied_at_end": qc_satisfied_at_end,
            "transitions": transitions,
            "terminated": terminated,
        }
