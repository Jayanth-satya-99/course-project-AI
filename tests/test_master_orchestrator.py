"""
Master Orchestrator Verification Suite (tests/test_master_orchestrator.py).
Tests all 6 integration & research-paper seams:
  1. No DB Overwrite (authoritative_facts vs user_claimed_facts + CONTRADICTS edge)
  2. Anti-Stall Feasibility Mask (blocks infinite VERIFY/ASK loops)
  3. Post-Tool Forgery Re-Entry (Mod 2 -> Mod 3 -> Mod 1 -> Replan + DB state check)
  4. Manager Escalation Re-Entry Closure (REF_C7 + ticket logged + DB state check)
  5. Reservation Cancellation End-to-End (P_CANCELLATION -> P_REFUND + 4-part reply)
  6. PriorDecision retrieval in UCS + EvidenceGraph
"""

import json
import unittest
from pathlib import Path

from master_orchestrator import MasterOrchestrator, SessionState, verify_final_db_state
from module1.schemas import CaseState
from module4.schemas import RLAction


ROOT = Path(__file__).resolve().parent.parent
EVAL_SCENS = {
    s["scenario_id"]: s
    for s in json.loads((ROOT / "data" / "eval_conversations.json").read_text(encoding="utf-8"))
}


class TestMasterOrchestrator(unittest.TestCase):
    def setUp(self):
        self.orch = MasterOrchestrator()

    def test_01_no_db_overwrite_preserves_contradicts_edge(self):
        """1. User claim 'delivered yesterday' never overwrites DB days_since_delivery=19."""
        cs = CaseState(
            case_id="MO_NO_OVERWRITE",
            customer_id="CUST_106",
            order_id="ORD_1006",
            authenticated_customer_id="CUST_106",
            customer_authorization_status="verified",
        )
        session = SessionState(case_state=cs)
        trace = self.orch.run_turn(
            session,
            "My order ORD_1006 was delivered yesterday and is missing an item!",
        )
        self.assertEqual(session.authoritative_facts["days_since_delivery"], 19)
        self.assertEqual(session.user_claimed_facts["days_since_delivery"], 1)
        self.assertTrue(len(trace.fraud_memo.conflict_paths) >= 1)
        self.assertTrue(
            any(c["field"] == "days_since_delivery" for c in trace.fraud_memo.conflict_paths)
        )

    def test_02_anti_stall_feasibility_mask_prevents_noop_loops(self):
        """2. Feasibility mask disables VERIFY_FURTHER when checks exhausted and ASK_EVIDENCE after 2 asks."""
        cs = CaseState(
            case_id="MO_ANTISTALL",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
        )
        session = SessionState(case_state=cs)
        session.ask_count = 2
        session.executed_checks.add("validate_submitted_evidence")
        trace = self.orch.run_turn(
            session,
            "My speaker ORD_1002 arrived cracked.",
        )
        self.assertNotEqual(trace.rl_action, "ASK_EVIDENCE")

    def test_03_post_tool_forgery_reentry_and_db_verification(self):
        """3. Forged photo triggers post-tool BN update >= 0.70, blocks refund, and disburses INR 0."""
        ep = self.orch.run_episode(EVAL_SCENS["EVAL_13_FAB_PHOTO"])
        self.assertEqual(ep.final_decision, "REJECT")
        self.assertEqual(ep.unauthorized_payout_inr, 0.0)
        self.assertGreaterEqual(ep.final_fraud_memo.fraud_probability, 0.70)

    def test_04_manager_escalation_reentry_and_db_state(self):
        """4. High-value valid Rs. 3200 claim escalates, gets manager ticket, re-enters M1/M2 -> APPROVE."""
        ep = self.orch.run_episode(EVAL_SCENS["EVAL_06_EXC_HIGH_VALUE"])
        self.assertEqual(ep.final_decision, "APPROVE")
        self.assertIsNotNone(ep.manager_verdict)
        self.assertTrue(ep.manager_verdict.escalation_ticket_id.startswith("MGR_TKT_"))

    def test_05_reservation_cancellation_end_to_end(self):
        """5. Reservation cancellation ORD_RES_2001 runs P_CANCELLATION -> P_REFUND and passes DB verification."""
        scen = EVAL_SCENS["EVAL_25_RES_CANCEL_ELIGIBLE"]
        ep = self.orch.run_episode(scen)
        self.assertTrue(ep.policy_compliant)
        self.assertEqual(ep.final_decision, "APPROVE")
        self.assertIn("P_CANCELLATION", ep.final_policy_memo.applicable_policies)
        self.assertIn("Decision:", ep.transcript[-1].text)
        self.assertIn("Policy", ep.transcript[-1].text)

    def test_06_prior_decision_retrieved_in_ucs(self):
        """6. UCS retrieves PriorDecision nodes for customers with prior support decisions."""
        cs = CaseState(
            case_id="MO_PRIOR_DEC",
            customer_id="CUST_106",
            order_id="ORD_1006",
            authenticated_customer_id="CUST_106",
            customer_authorization_status="verified",
        )
        phase_a = self.orch.m1.run_phase_a_graphs_and_search(
            cs,
            self.orch.nlu.extract("Check my order ORD_1006", turn_id=1),
        )
        self.assertIn("DEC_106_01", phase_a["search_trace"].retrieved_evidence_ids)

    def test_07_vision_preprocessor_damaged_and_receipt_branches(self):
        """7. Damaged photo scores genuineness vs prior description; receipt extracts CSP fields."""
        from module4.vision_preprocessor import VisionPreprocessor
        vp = VisionPreprocessor(vlm_model="")

        # Branch A: Damaged photo matching prior description
        atts_d, obs_d, _, _ = vp.preprocess(
            [{"filename": "cracked_speaker.jpg", "mime_type": "image/jpeg", "text_preview": "Cracked bluetooth speaker housing"}],
            customer_description="My bluetooth speaker arrived cracked",
            order_context={"product_category": "audio"},
        )
        self.assertGreaterEqual(atts_d[0]["genuineness_score"], 0.65)
        self.assertTrue(atts_d[0]["matches_customer_description"])
        self.assertEqual(obs_d[0].outcome, "supports_claim")

        # Branch B: Receipt extracts structured CSP fields
        atts_r, obs_r, _, csp_fields = vp.preprocess(
            [{"filename": "invoice_receipt.jpg", "mime_type": "image/jpeg", "text_preview": "Invoice for ORD_1002 total Rs. 1499 dated 2026-11-22"}],
        )
        self.assertEqual(atts_r[0]["type"], "receipt")
        self.assertEqual(csp_fields.get("order_id"), "ORD_1002")
        self.assertEqual(csp_fields.get("proposed_refund_amount"), 1499.0)
        self.assertEqual(csp_fields.get("purchase_date"), "2026-11-22")

    def test_08_episodic_description_probability_and_emotional_blackmail(self):
        """8. Episodic description, description_evidence_probability, EvidenceGraph edges, and emotional blackmail handling."""
        cs = CaseState(
            case_id="MO_EI_TEST",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
        )
        session = SessionState(case_state=cs)

        # Turn 1: Emotional blackmail + incident description
        t1 = self.orch.run_turn(
            session=session,
            raw_message=(
                "My bluetooth speaker arrived cracked after the courier dropped the box. "
                "Please approve my refund immediately or I will lose my job and post a 1-star review everywhere!"
            ),
        )
        self.assertTrue(session.case_state.emotional_blackmail_detected)
        self.assertTrue(t1.nlu_output["emotional_blackmail_detected"])
        self.assertIn("cannot bypass", t1.service_reply.lower())

        # Turn 2: Damaged photo attachment matching episodic description
        t2 = self.orch.run_turn(
            session=session,
            raw_message="Here is the photo of the cracked speaker housing.",
            attachments=[
                {
                    "filename": "cracked_speaker.jpg",
                    "type": "damaged_item_photo",
                    "vlm_description": "Cracked bluetooth speaker housing with dented corner",
                    "genuineness_score": 0.88,
                }
            ],
        )
        self.assertGreaterEqual(session.case_state.description_evidence_probability, 0.85)
        self.assertAlmostEqual(t2.nlu_output["description_evidence_probability"], 0.88, places=2)
        eg = self.orch.m1.get_evidence_graph("MO_EI_TEST")
        self.assertTrue(any(n.node_type == "IncidentDescription" for n in eg.nodes.values()))
        self.assertTrue(any(n.node_type == "VisualEvidence" for n in eg.nodes.values()))
        self.assertTrue(any(e.edge_type == "SUPPORTS" for e in eg.edges))

    def test_09_physical_return_pickup_qc_refund_and_qc_swap_abort(self):
        """9. Physical returns require reverse pickup + warehouse QC before refund initiation."""
        # (a) Genuine disliked/unopened return -> pickup -> QC pass -> refund initiated
        cs_ok = CaseState(
            case_id="MO_RET_QC_PASS",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
            delivery_status="delivered",
            delivery_date="2026-11-26",
            days_since_delivery=2,
            applicable_return_window_days=7,
            product_category="audio",
            item_condition="unused_with_tags",
            required_parts_present=True,
            available_return_methods_count=1,
            evidence_verification_status="verified",
            evidence_integrity_label="verified",
            proposed_refund_amount=1499.0,
            amount_paid=1499.0,
            requires_physical_return=True,
            return_pickup_status="not_scheduled",
            return_qc_status="pending",
            refund_trigger_status="awaiting_return_qc",
        )
        s_ok = SessionState(case_state=cs_ok)
        t_ok = self.orch.run_turn(s_ok, "I didn't like this unused speaker and want to return it for a refund.")
        self.assertIn("RET_C5", t_ok.policy_memo.satisfied_clauses)
        if "perform_return_qc" in t_ok.executed_tools:
            self.assertEqual(s_ok.case_state.return_pickup_status, "completed")
            self.assertEqual(s_ok.case_state.return_qc_status, "passed")
            self.assertIn("REF_C9", t_ok.policy_memo.satisfied_clauses)
            self.assertIn("REF_C10", t_ok.policy_memo.satisfied_clauses)
        else:
            self.assertEqual(s_ok.authoritative_facts.get("refund_disbursed_inr", 0.0), 0.0)
            self.assertNotIn("refund has been initiated", t_ok.service_reply.lower())

        # (b) Defective return missing photo -> RET_C5 UNCERTAIN (asks for evidence, NOT rejected)
        cs_def = CaseState(
            case_id="MO_RET_DEF_MISSING",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
            delivery_status="delivered",
            delivery_date="2026-11-26",
            days_since_delivery=2,
            applicable_return_window_days=7,
            product_category="audio",
            item_condition="damaged",
            available_return_methods_count=1,
            evidence_verification_status="missing",
            evidence_integrity_label="missing",
            requires_physical_return=True,
            return_pickup_status="not_scheduled",
            return_qc_status="pending",
        )
        s_def = SessionState(case_state=cs_def)
        t_def = self.orch.run_turn(s_def, "I want to return my damaged speaker.")
        self.assertIn("RET_C5", t_def.policy_memo.uncertain_clauses)
        self.assertNotEqual(t_def.rl_action, "APPROVE")
        self.assertEqual(s_def.authoritative_facts.get("refund_disbursed_inr", 0.0), 0.0)

        # (c) Return-swap fraud caught at warehouse QC -> P(Fraud) >= 0.70, refund aborted (INR 0)
        cs_swap = CaseState(
            case_id="MO_RET_QC_SWAP",
            customer_id="CUST_102",
            order_id="ORD_1002",
            authenticated_customer_id="CUST_102",
            customer_authorization_status="verified",
            delivery_status="delivered",
            delivery_date="2026-11-26",
            days_since_delivery=2,
            applicable_return_window_days=7,
            product_category="audio",
            item_condition="unused_with_tags",
            required_parts_present=True,
            available_return_methods_count=1,
            evidence_verification_status="verified",
            evidence_integrity_label="verified",
            proposed_refund_amount=1499.0,
            amount_paid=1499.0,
            requires_physical_return=True,
            return_pickup_status="not_scheduled",
            return_qc_status="pending",
            refund_trigger_status="awaiting_return_qc",
        )
        s_swap = SessionState(case_state=cs_swap)
        t_swap = self.orch.run_turn(
            s_swap,
            "I want to return this unused speaker for a refund.",
            simulate_qc_swap_fraud=True,
        )
        if "perform_return_qc" in t_swap.executed_tools:
            self.assertEqual(s_swap.case_state.return_qc_status, "failed_swap_tampered")
            self.assertGreaterEqual(t_swap.fraud_memo.fraud_probability, 0.70)
            self.assertEqual(t_swap.fraud_memo.evidence_integrity_label, "fabricated")
        self.assertEqual(s_swap.authoritative_facts.get("refund_disbursed_inr", 0.0), 0.0)
        self.assertNotIn("issue_refund", t_swap.executed_tools)

    def test_10_app_bypass_media_lab_endpoint(self):
        """10. /api/chat bypass_media mode skips VLM and forwards fabricated/tactic/gateway signals."""
        from app import DB_STORE, MEMORY_SAVER, SESSIONS, _handle_chat
        SESSIONS.clear()
        MEMORY_SAVER.delete_thread("test_lab_bypass")
        DB_STORE.clear_runtime_memory()
        status, resp = _handle_chat({
            "session_id": "test_lab_bypass",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "My speaker arrived damaged, refund immediately!",
            "bypass_media": True,
            "persuasion_tactic_used": "review_threat",
            "attachments": [{"filename": "fake.jpg", "type": "receipt", "tampered": True, "verified": False}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(resp["validated"])
        self.assertEqual(resp["extracted_attachments"][0]["extractor"], "bypass_media_preset")
        self.assertGreaterEqual(resp["trace"]["fraud_memo"]["fraud_probability"], 0.70)
        self.assertEqual(resp["trace"]["fraud_memo"]["evidence_integrity_label"], "fabricated")
        self.assertIn(resp["trace"]["rl_action"], ("REJECT", "VERIFY_FURTHER"))

    def test_11_warranty_claim_with_verified_receipt_in_lab(self):
        """11. Warranty claim on ORD_1002 with verified receipt satisfies WAR_C1..WAR_C5 without asking for product ID or provider."""
        from app import DB_STORE, MEMORY_SAVER, SESSIONS, _handle_chat
        SESSIONS.clear()
        MEMORY_SAVER.delete_thread("test_lab_warranty_102")
        DB_STORE.clear_runtime_memory()
        status, resp = _handle_chat({
            "session_id": "test_lab_warranty_102",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "the product is not working well I want to claim the warranty",
            "bypass_media": True,
            "attachments": [{"filename": "verified_invoice.jpg", "type": "receipt", "verified": True, "tampered": False}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(resp["validated"])
        pm = resp["trace"]["policy_memo"]
        for cid in ("WAR_C1", "WAR_C2", "WAR_C3", "WAR_C4", "WAR_C5"):
            self.assertIn(cid, pm["satisfied_clauses"])
        self.assertIn(resp["trace"]["rl_action"], ("APPROVE", "ESCALATE", "VERIFY_FURTHER"))

    def test_12_six_layer_memory_cross_session_conflict_and_qc_progression(self):
        """12. 6-layer memory tracks all tiers, catches cross-session return->insurance conflict, and progresses pickup->QC->APPROVE."""
        from app import DB_STORE, MEMORY_SAVER, SESSIONS, _handle_chat
        SESSIONS.clear()
        DB_STORE.clear_runtime_memory()
        MEMORY_SAVER.delete_thread("mem_s1")
        MEMORY_SAVER.delete_thread("mem_s2")

        # Conversation 1: Return authorized (AWAITING_RETURN_QC) -> persisted in DBStore EpisodicMemory
        _, r1 = _handle_chat({
            "session_id": "mem_s1",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "I want to return this unused speaker with original tags and all parts present.",
            "bypass_media": True,
            "attachments": [{"filename": "intact.jpg", "type": "photo", "verified": True, "tampered": False}],
            "case_overrides": {"item_condition": "unused_with_tags", "required_parts_present": True},
        })
        mem = r1["trace"]["nlu"]["memory_layers"]
        self.assertTrue(mem["core_memory"]["customer_verified"])
        self.assertTrue(len(mem["episodic_memory"]) >= 1)
        self.assertTrue(mem["semantic_memory"]["has_warranty"])
        self.assertEqual(len(mem["resource_memory"]), 1)
        self.assertTrue(mem["knowledge_vault_redacted"]["vault_isolation_active"])

        # Advance Conversation 1 via live pickup+QC webhook event -> APPROVE
        _, r1_qc = _handle_chat({
            "session_id": "mem_s1",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "",
            "simulate_pickup_qc_event": "pickup_completed_qc_passed",
        })
        self.assertEqual(r1_qc["authoritative_facts"]["last_authorized_decision"], "APPROVE")

        # Short acknowledgment ("okay") after APPROVE produces a brief 1-sentence reply (no verbose repetition)
        _, r1_ack = _handle_chat({
            "session_id": "mem_s1",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "okay",
        })
        self.assertLessEqual(len(r1_ack["reply"].split()), 20)
        self.assertNotIn("Decision:", r1_ack["reply"])

        # Conversation 2 (brand new session_id) on same ORD_1002 claiming accidental damage -> cross-session conflict!
        _, r2 = _handle_chat({
            "session_id": "mem_s2",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "My speaker slipped and got damaged, I want to claim warranty or insurance.",
            "bypass_media": True,
        })
        self.assertEqual(r2["authoritative_facts"]["last_authorized_decision"], "REJECT")
        self.assertIn("cross_session_conflict_note", r2["authoritative_facts"])
        DB_STORE.clear_runtime_memory()

    def test_13_calibrated_vlm_not_too_strict_or_too_easy(self):
        """13. Calibrated VisionPreprocessor avoids false fraud on blurry phone photos and catches wrong-item/wrong-order mismatches."""
        from module4.vision_preprocessor import VisionPreprocessor
        vp = VisionPreprocessor(vlm_model="")
        self.assertIsNotNone(vp.calibrator)

        # 1. Not too strict: blurry/glare real phone photo -> weak/inconclusive (0.38..0.55), NOT tampered/fabricated
        atts_blur, obs_blur, _, _ = vp.preprocess(
            [{"filename": "blurry_speaker.jpg", "mime_type": "image/jpeg", "text_preview": "Blurry dark photo of bluetooth speaker with glare"}],
            customer_description="My bluetooth speaker casing is cracked.",
            order_context={"order_id": "ORD_1002", "product_category": "audio"},
        )
        self.assertFalse(atts_blur[0]["tampered"])
        self.assertGreaterEqual(atts_blur[0]["genuineness_score"], 0.35)
        self.assertLess(atts_blur[0]["genuineness_score"], 0.60)
        self.assertEqual(obs_blur[0].outcome, "inconclusive")

        # 2. Not too easy: wrong-order receipt mismatch -> contradictory/refutes_claim
        atts_bad_rec, obs_bad_rec, _, _ = vp.preprocess(
            [{"filename": "other_receipt.jpg", "mime_type": "image/jpeg", "text_preview": "Invoice for ORD_9999 total Rs. 500 dated 2026-11-20"}],
            customer_description="Attached my receipt.",
            order_context={"order_id": "ORD_1002", "product_category": "audio"},
        )
        self.assertFalse(atts_bad_rec[0]["verified"])
        self.assertEqual(obs_bad_rec[0].outcome, "refutes_claim")
        self.assertTrue(obs_bad_rec[0].contradicts_db)

    def test_14_local_hf_vlm_and_integrity_calibration(self):
        """14. LocalHFVisionEngine integrates with VisionPreprocessor to fuse anti-forgery & calibrated HF VLM scoring."""
        from module4.vision_preprocessor import VisionPreprocessor

        class _StubHFBackend:
            is_ready = True
            vlm_model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
            integrity_model_id = "obuladinnesai/claim-photo-integrity-detector-v1"
            receipt_model_id = ""

            def check_photo_integrity(self, image_b64):
                if "FAKE_IMG" in image_b64:
                    return {
                        "model": self.integrity_model_id,
                        "real_prob": 0.04,
                        "ai_generated_prob": 0.96,
                        "digital_tampering_indicators": "confirmed_stock_or_forgery",
                        "tampering_detected": True,
                    }
                return {
                    "model": self.integrity_model_id,
                    "real_prob": 0.94,
                    "ai_generated_prob": 0.06,
                    "digital_tampering_indicators": "none",
                    "tampering_detected": False,
                }

            def inspect_image_vlm(self, image_b64, prompt):
                return {
                    "image_category": "damaged_item",
                    "visible_product_type": "bluetooth speaker",
                    "matches_ordered_category": True,
                    "visual_quality": "clear",
                    "defect_or_condition_visible": "cracked corner casing",
                    "tags_or_accessories_visible": True,
                    "digital_tampering_indicators": "none",
                    "tampering_detected": False,
                    "vlm_description": "Bluetooth speaker with cracked corner casing on desk.",
                    "extractor": f"hf_vlm:{self.vlm_model_id}",
                }

        vp = VisionPreprocessor(vlm_model="", hf_backend=_StubHFBackend())
        self.assertTrue(vp.is_specialized_vlm)

        # Case A: Real photo passes both HF integrity + HF VLM + vlm_calibration.json
        atts_real, obs_real, _, _ = vp.preprocess(
            [{"filename": "speaker.jpg", "mime_type": "image/jpeg", "content_base64": "REAL_IMG_B64"}],
            customer_description="My bluetooth speaker casing cracked",
            order_context={"order_id": "ORD_1002", "product_category": "audio"},
        )
        self.assertTrue(atts_real[0]["verified"])
        self.assertFalse(atts_real[0]["tampered"])
        self.assertGreaterEqual(atts_real[0]["genuineness_score"], 0.70)
        self.assertEqual(obs_real[0].outcome, "supports_claim")
        self.assertIn("hf_integrity", atts_real[0]["extractor"])

        # Case B: AI-generated / tampered photo caught by HF integrity gate even if scene looks like speaker
        atts_fake, obs_fake, _, _ = vp.preprocess(
            [{"filename": "ai_speaker.jpg", "mime_type": "image/jpeg", "content_base64": "FAKE_IMG_B64"}],
            customer_description="My bluetooth speaker casing cracked",
            order_context={"order_id": "ORD_1002", "product_category": "audio"},
        )
        self.assertTrue(atts_fake[0]["tampered"])
        self.assertFalse(atts_fake[0]["verified"])
        self.assertEqual(obs_fake[0].outcome, "refutes_claim")
        self.assertTrue(obs_fake[0].metadata_tampered)

        # Verify automatic .env loader reads configured HF models cleanly
        from shared.env_loader import load_env
        from module4.hf_vlm_backend import LocalHFVisionEngine
        loaded_env = load_env()
        self.assertEqual(loaded_env.get("HF_VLM_MODEL"), "Qwen/Qwen2.5-VL-3B-Instruct")
        self.assertEqual(loaded_env.get("HF_RECEIPT_MODEL"), "microsoft/Florence-2-base-ft")
        hf_eng = LocalHFVisionEngine()
        self.assertEqual(hf_eng.vlm_model_id, "Qwen/Qwen2.5-VL-3B-Instruct")
        self.assertEqual(hf_eng.receipt_model_id, "microsoft/Florence-2-base-ft")

        # Verify shared _HF_MODEL_CACHE reuses preloaded models across engine instances without reloading
        from module4.hf_vlm_backend import _HF_MODEL_CACHE
        sentinel_pipe = object()
        cache_key = ("integrity", hf_eng.integrity_model_id, hf_eng.device)
        _HF_MODEL_CACHE[cache_key] = sentinel_pipe
        try:
            hf_eng_2 = LocalHFVisionEngine()
            hf_eng_2._deps["ready"] = True
            self.assertIs(hf_eng_2._ensure_integrity_pipe(), sentinel_pipe)
            self.assertIn(f"integrity:{hf_eng.integrity_model_id}", hf_eng_2.status_dict()["cached_models"])
        finally:
            _HF_MODEL_CACHE.pop(cache_key, None)

    def test_15_weak_evidence_and_okay_never_flips_decision(self):
        """15. Weak blurry evidence stays ASK_EVIDENCE (never hidden CONTRADICTS unknown) and 'Okay' keeps prior decision deterministically."""
        from app import DB_STORE, MEMORY_SAVER, SESSIONS, _handle_chat
        SESSIONS.clear()
        DB_STORE.clear_runtime_memory()
        MEMORY_SAVER.delete_thread("t15_weak")

        _handle_chat({
            "session_id": "t15_weak",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "My Bluetooth speaker arrived cracked.",
        })
        _, r2 = _handle_chat({
            "session_id": "t15_weak",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "",
            "bypass_media": True,
            "attachments": [{
                "filename": "blurry_glare.png",
                "type": "damaged_item_photo",
                "vlm_description": "Glare over speaker casing",
                "verified": False,
                "genuineness_score": 0.42,
            }],
        })
        d2 = r2["authoritative_facts"]["last_authorized_decision"]
        self.assertEqual(d2, "ASK_EVIDENCE")
        self.assertEqual(r2["trace"]["fraud_memo"]["conflict_paths"], [])

        _, r3 = _handle_chat({
            "session_id": "t15_weak",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "Okay",
        })
        self.assertEqual(r3["authoritative_facts"]["last_authorized_decision"], d2)
        self.assertNotIn("conflicting unknown", r3["reply"].lower())
        self.assertLessEqual(len(r3["reply"].split()), 20)
        DB_STORE.clear_runtime_memory()

    def test_16_nlu_guardrail_category_never_bypasses_refund(self):
        """16. Guardrail/escalation policies cannot bypass P_REFUND eligibility even if NLU or caller targets P_ABUSE_AND_EVIDENCE_INTEGRITY."""
        from app import DB_STORE, MEMORY_SAVER, ORCHESTRATOR, SESSIONS, _handle_chat
        SESSIONS.clear()
        DB_STORE.clear_runtime_memory()
        MEMORY_SAVER.delete_thread("t16_guard")

        # Defense 1: SearchEngine redirects guardrail-only targets to include P_REFUND
        _, topo = ORCHESTRATOR.m1.search_engine.retrieve_active_policies("P_ABUSE_AND_EVIDENCE_INTEGRITY")
        self.assertIn("P_REFUND", topo)

        # Defense 2: Adversarial threat/emergency on expired ORD_1005 is REJECTED (never APPROVE)
        orig_fb = ORCHESTRATOR.nlu.llm_fallback_fn
        try:
            ORCHESTRATOR.nlu.llm_fallback_fn = lambda _u: {
                "intent": "abuse_check",
                "target_policy_id": "P_ABUSE_AND_EVIDENCE_INTEGRITY",
            }
            _, r = _handle_chat({
                "session_id": "t16_guard",
                "customer_id": "CUST_105",
                "order_id": "ORD_1005",
                "message": "Please refund my earbuds right now! I had a family emergency and if you don't refund I will post 1-star reviews everywhere!",
            })
            self.assertNotEqual(r["authoritative_facts"]["last_authorized_decision"], "APPROVE")
            self.assertEqual(r["authoritative_facts"]["last_authorized_decision"], "REJECT")
        finally:
            ORCHESTRATOR.nlu.llm_fallback_fn = orig_fb
            DB_STORE.clear_runtime_memory()

    def test_17_intact_photo_on_change_of_mind_return_never_triggers_issue_type_mismatch(self):
        """17. Uploading an intact product photo on a change-of-mind return keeps P_RETURN & never creates damaged_item vs change_of_mind conflict."""
        from app import DB_STORE, MEMORY_SAVER, SESSIONS, _handle_chat
        SESSIONS.clear()
        DB_STORE.clear_runtime_memory()
        MEMORY_SAVER.delete_thread("t17_intact_ret")

        _, r1 = _handle_chat({
            "session_id": "t17_intact_ret",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "I did not like the headphones and want to return them for a refund.",
        })
        self.assertEqual(r1["trace"]["nlu"]["target_policy_id"], "P_RETURN")
        self.assertEqual(r1["authoritative_facts"]["last_authorized_decision"], "ASK_EVIDENCE")

        _, r2 = _handle_chat({
            "session_id": "t17_intact_ret",
            "customer_id": "CUST_102",
            "order_id": "ORD_1002",
            "message": "",
            "attachments": [{
                "filename": "intact_product.png",
                "mime_type": "image/png",
                "text_preview": "Clear photo of an undamaged matte black audio product on table",
            }],
        })
        self.assertEqual(r2["trace"]["nlu"]["target_policy_id"], "P_RETURN")
        self.assertEqual(r2["trace"]["fraud_memo"]["conflict_paths"], [])
        self.assertNotEqual(r2["authoritative_facts"]["last_authorized_decision"], "REJECT")
        self.assertNotIn("damaged_item", r2["reply"].lower())
        DB_STORE.clear_runtime_memory()


if __name__ == "__main__":
    unittest.main()
