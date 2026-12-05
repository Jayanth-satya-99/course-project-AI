"""
Policy-Adherent Agent — Web Application Backend (app.py)
======================================================
Zero-dependency HTTP server (ThreadingHTTPServer) wired to:
  - DBStore (MongoDB when available, automatic fallback to data/mock_db.json)
  - VisionPreprocessor (Ollama VLM for image extraction + text/file fallback)
  - MasterOrchestrator (5-module pipeline)
  - OpenAICompatibleLLMClient (Ollama llama3.2:3b) with deterministic fallback
Run with: python3 app.py  ->  http://127.0.0.1:5050
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

from shared.env_loader import load_env

load_env()


def _maybe_reexec_hf_python() -> None:
    """When run directly with a Python lacking HF packages, switch to the Python 3.10+ HF env."""
    if __name__ != "__main__":
        return
    if os.environ.get("USE_HF_VISION", "1") == "0" or os.environ.get("_AGY_HF_REEXEC") == "1":
        return
    try:
        import PIL  # type: ignore  # noqa: F401
        import torch  # type: ignore  # noqa: F401
        import torchvision  # type: ignore  # noqa: F401
        import transformers  # type: ignore  # noqa: F401
        return
    except Exception:
        pass

    root_dir = Path(__file__).resolve().parent
    candidates = [
        str(root_dir / ".venv" / "bin" / "python3"),
        "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3",
        "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
        "/usr/local/bin/python3",
    ]
    seen = {os.path.realpath(sys.executable)}
    for cand in candidates:
        if not os.path.exists(cand):
            continue
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        try:
            probe = subprocess.run(
                [cand, "-c", "import torch, torchvision, transformers, PIL"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            if probe.returncode == 0:
                print(f"[startup] Re-launching app.py with Hugging Face Python environment: {cand}", flush=True)
                env = dict(os.environ)
                env["_AGY_HF_REEXEC"] = "1"
                os.execve(cand, [cand, *sys.argv], env)
        except Exception:
            continue


_maybe_reexec_hf_python()

from data.db_store import DBStore
from master_orchestrator import MasterOrchestrator, SessionState
from module1.schemas import CaseState
from module4.vision_preprocessor import VisionPreprocessor
from module5.llm_client import DeterministicMockLLMClient, OpenAICompatibleLLMClient
from shared.memory_saver import InMemorySaver


ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = ROOT / "templates"
STATIC_DIR = ROOT / "static"


def _select_llm_client():
    """Use Ollama (llama3.2:3b) if reachable or LLM_BASE_URL is set; else fallback cleanly."""
    if os.environ.get("LLM_BASE_URL") or os.environ.get("LLM_BACKEND") == "openai":
        return OpenAICompatibleLLMClient(
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
            model=os.environ.get("LLM_MODEL", "llama3.2:3b"),
        )
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.6) as r:
            if r.status == 200:
                return OpenAICompatibleLLMClient(
                    base_url="http://127.0.0.1:11434/v1",
                    model=os.environ.get("LLM_MODEL", "llama3.2:3b"),
                )
    except Exception:
        pass
    return DeterministicMockLLMClient()


DB_STORE = DBStore(runtime_memory_path=str(ROOT / "data" / "runtime_memory.json"))
VISION_PREPROCESSOR = VisionPreprocessor()
LLM_CLIENT = _select_llm_client()
ORCHESTRATOR = MasterOrchestrator(llm_client=LLM_CLIENT, db_store=DB_STORE)
MEMORY_SAVER = InMemorySaver()
SESSIONS: Dict[str, SessionState] = {}


def _build_session_from_db(session_id: str, bundle: Dict[str, Any]) -> SessionState:
    """Create a SessionState strictly from DB records (zero hardcoded customer/order values)."""
    cid = bundle["customer_id"]
    oid = bundle["order_id"]
    order = bundle.get("order") or {}
    cust = bundle.get("customer") or {}
    ful = bundle.get("fulfillment_log") or {}
    ext = bundle.get("external_verification") or {}

    cs = CaseState(
        case_id=f"WEB_{session_id}",
        customer_id=cid,
        order_id=oid,
        authenticated_customer_id=cid,
        customer_authorization_status="verified",
    )
    for src in (order, cust, ful, ext):
        for k, v in src.items():
            if v is not None:
                cs.authoritative_facts[k] = v
                if hasattr(cs, k):
                    setattr(cs, k, v)
                    cs.field_sources[k] = "db"

    if cs.order_exists is None:
        cs.order_exists = True
        cs.authoritative_facts["order_exists"] = True
    if not cs.claim_date:
        deliv_str = order.get("delivery_date")
        days_since = order.get("days_since_delivery")
        computed_date = None
        if deliv_str and days_since is not None:
            try:
                dt = datetime.strptime(str(deliv_str), "%Y-%m-%d") + timedelta(days=int(float(days_since)))
                computed_date = dt.strftime("%Y-%m-%d")
            except Exception:
                computed_date = None
        cs.claim_date = computed_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not cs.claimed_product_id and (cs.ordered_product_id or cs.product_id):
        cs.claimed_product_id = cs.ordered_product_id or cs.product_id
    if cs.proposed_refund_amount is None:
        if cs.proposed_payout is not None:
            cs.proposed_refund_amount = float(cs.proposed_payout)
        elif cs.amount_paid is not None:
            cs.proposed_refund_amount = float(cs.amount_paid)
    payment = bundle.get("payment") or {}
    if cs.refund_method is None and payment.get("status") == "settled":
        cs.refund_method = "original_source"
        cs.authoritative_facts["refund_method"] = "original_source"
        cs.field_sources["refund_method"] = "db"

    session = SessionState(case_state=cs)
    session.memory.load_cross_session_episodes(bundle.get("cross_session_episodes", []))
    session.memory.core.customer_verified = True
    session.memory.core.claims_last_30_days = int(cs.claims_last_30_days or 0)
    session.memory.core.refund_to_order_ratio = float(cs.refund_to_order_ratio or 0.0)
    session.memory.vault.customer_id = cid
    session.memory.vault.order_id = oid
    session.memory.vault.payment_id = (bundle.get("payment") or {}).get("payment_id")
    SESSIONS[session_id] = session
    MEMORY_SAVER.put(
        {"configurable": {"thread_id": session_id}},
        {"session": session, "turn_id": 0},
        metadata={"customer_id": cid, "order_id": oid},
    )
    return session


def _serialize_trace(tr: Any) -> Dict[str, Any]:
    return {
        "turn_id": tr.turn_id,
        "customer_message": tr.customer_msg.text,
        "attachments": tr.customer_msg.attachments,
        "nlu": tr.nlu_output,
        "policy_memo": tr.policy_memo.model_dump(),
        "fraud_memo": tr.fraud_memo.model_dump(),
        "minimax_action": tr.minimax_action,
        "rl_action": tr.rl_action,
        "executed_tools": tr.executed_tools,
        "replans_triggered": tr.replans_triggered,
        "guard_blocks": tr.guard_blocks,
        "manager_verdict": tr.manager_verdict.model_dump() if tr.manager_verdict else None,
        "audit_report": tr.audit_report.model_dump(),
        "service_reply": tr.service_reply,
        "step_chain": tr.step_chain,
    }


def _handle_start_session(payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
    session_id = str(payload.get("session_id", "default_web_session"))
    cid = str(payload.get("customer_id", "")).strip().upper()
    oid = str(payload.get("order_id", "")).strip().upper()

    ok, reason, bundle = DB_STORE.validate_customer_and_order(cid, oid)
    if not ok:
        return 400, {"error": reason, "validated": False, "db_backend": DB_STORE.backend}

    session = _build_session_from_db(session_id, bundle)
    order = bundle["order"]
    return 200, {
        "validated": True,
        "session_id": session_id,
        "db_backend": DB_STORE.backend,
        "customer_id": cid,
        "order_id": oid,
        "order_summary": {
            "product_category": order.get("product_category"),
            "amount_paid": order.get("amount_paid"),
            "fulfillment_status": order.get("fulfillment_status"),
            "days_since_delivery": order.get("days_since_delivery"),
            "requires_physical_return": order.get("requires_physical_return", False),
            "return_pickup_status": order.get("return_pickup_status", "not_applicable"),
            "return_qc_status": order.get("return_qc_status", "not_applicable"),
            "refund_stage": order.get("refund_stage", "not_started"),
        },
        "message": (
            f"Your account and order (₹{order.get('amount_paid', 0)}, "
            f"status: {order.get('fulfillment_status', 'unknown')}) are verified. "
            "What issue are you facing with this order?"
        ),
        "authoritative_facts": dict(session.authoritative_facts),
    }


def _handle_chat(payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
    msg = str(payload.get("message", "")).strip()
    raw_atts = list(payload.get("attachments") or [])
    qc_ev_init = str(payload.get("simulate_pickup_qc_event") or "").strip()
    if not msg and not raw_atts and not qc_ev_init:
        return 400, {"error": "Please enter a message or attach an image/file."}
    if not msg and qc_ev_init:
        msg = f"Courier/QC status update: {qc_ev_init.replace('_', ' ')}."

    session_id = str(payload.get("session_id", "default_web_session"))
    cid = str(payload.get("customer_id") or "").strip().upper()
    oid = str(payload.get("order_id") or "").strip().upper()

    # Extract IDs from message if not yet provided
    if not cid:
        m_c = re.search(r"\b(CUST[-_]?\d+)\b", msg, re.IGNORECASE)
        if m_c:
            cid = m_c.group(1).upper().replace("-", "_")
    if not oid:
        m_o = re.search(r"\b(ORD[-_A-Z]*\d+)\b", msg, re.IGNORECASE)
        if m_o:
            oid = m_o.group(1).upper().replace("-", "_")

    just_created = False
    ckpt = MEMORY_SAVER.get({"configurable": {"thread_id": session_id}})
    if ckpt and "session" in ckpt:
        session = ckpt["session"]
        SESSIONS[session_id] = session
    elif session_id not in SESSIONS:
        ok, reason, bundle = DB_STORE.validate_customer_and_order(cid, oid)
        if not ok:
            return 200, {
                "session_id": session_id,
                "validated": False,
                "reply": reason,
                "trace": None,
                "db_backend": DB_STORE.backend,
            }
        session = _build_session_from_db(session_id, bundle)
        just_created = True
    else:
        session = SESSIONS[session_id]

    # Only ask what the issue is when the user literally sent an empty/greeting-only turn
    # (never block descriptive sentences with a hardcoded keyword allowlist).
    stripped_msg = re.sub(r"\b(CUST[-_]?\d+|ORD[-_A-Z]*\d+)\b", "", msg, flags=re.IGNORECASE).strip()
    is_greeting_only = bool(
        not raw_atts
        and not qc_ev_init
        and (
            not stripped_msg
            or re.match(
                r"^(?:hi|hello|hey|hii+|help|start|check|check my order|order|status|verify|good morning|good evening|good afternoon|please check)[.!?\s]*$",
                stripped_msg,
                re.IGNORECASE,
            )
        )
    )
    if (just_created or len(session.turn_traces) == 0) and is_greeting_only:
        order = session.authoritative_facts
        return 200, {
            "session_id": session_id,
            "validated": True,
            "db_backend": DB_STORE.backend,
            "reply": (
                f"Thank you! Your account and order (₹{order.get('amount_paid', 0)}, "
                f"status: {order.get('fulfillment_status', 'unknown')}) are verified. "
                f"Could you please tell me what issue you are facing with this order?"
            ),
            "trace": None,
            "authoritative_facts": dict(session.authoritative_facts),
        }

    bypass_media = bool(payload.get("bypass_media", False))
    persuasion_tactic_used = str(payload.get("persuasion_tactic_used", "none") or "none")
    simulate_gateway_failure = bool(payload.get("simulate_gateway_failure", False))
    simulate_qc_fail_condition = bool(payload.get("simulate_qc_fail_condition", False))
    simulate_qc_swap_fraud = bool(payload.get("simulate_qc_swap_fraud", False))
    case_overrides = payload.get("case_overrides") or {}
    if isinstance(case_overrides, dict):
        for k, v in case_overrides.items():
            if v is not None and v != "" and hasattr(session.case_state, k):
                setattr(session.case_state, k, v)
        if case_overrides.get("duplicate_claim_detected") is True:
            session.case_state.previous_refund_check_status = "duplicate_found"

    if bypass_media:
        from module3.schemas import EvidenceObservation
        processed_atts = []
        vision_obs = []
        summaries = []
        for idx, att in enumerate(raw_atts):
            is_tampered = bool(att.get("tampered", False))
            is_verified = bool(att.get("verified", False))
            is_dup_hash = bool(att.get("duplicate_hash_match", False))
            is_contra_db = bool(att.get("contradicts_db", False))
            g_score = float(att.get("genuineness_score", 0.05 if is_tampered else (0.92 if is_verified else 0.25)))
            v_desc = str(att.get("vlm_description") or att.get("extracted_summary") or att.get("filename") or f"preset_{idx}")
            att_type = str(att.get("type") or "damaged_item_photo")
            processed_atts.append({
                "filename": att.get("filename", f"preset_{idx}.jpg"),
                "type": att_type,
                "extractor": "bypass_media_preset",
                "verified": is_verified,
                "tampered": is_tampered,
                "genuineness_score": g_score,
                "vlm_description": v_desc,
                "extracted_summary": att.get("extracted_summary") or v_desc,
            })
            outcome = "refutes_claim" if (is_tampered or is_dup_hash or is_contra_db) else ("supports_claim" if is_verified else "inconclusive")
            vision_obs.append(
                EvidenceObservation(
                    source_type="external_evidence_verifier",
                    field="evidence_verification_status",
                    outcome=outcome,
                    metadata_tampered=is_tampered,
                    duplicate_hash_match=is_dup_hash,
                    contradicts_db=is_contra_db,
                    quality_score=g_score,
                )
            )
            summaries.append(f"[{att_type}: {v_desc}]")
        if any(a["tampered"] or att.get("duplicate_hash_match") for a, att in zip(processed_atts, raw_atts)):
            session.case_state.evidence_verification_status = "rejected"
            session.case_state.evidence_integrity_label = "fabricated"
        elif any(att.get("contradicts_db") for att in raw_atts):
            session.case_state.evidence_verification_status = "rejected"
            session.case_state.evidence_integrity_label = "contradictory"
        elif any(a["verified"] for a in processed_atts):
            session.case_state.evidence_verification_status = "verified"
            session.case_state.evidence_integrity_label = "verified"
            for a in processed_atts:
                if a["type"] == "police_fir":
                    session.case_state.police_report_verified = True
                elif a["type"] == "adjuster_report":
                    session.case_state.adjuster_report_status = "completed"
                elif a["type"] == "pod_screenshot":
                    session.case_state.carrier_pod_check_status = "verified_delivered"
        att_summary = " ".join(summaries)
        receipt_csp_fields = {}
    else:
        # Preprocess any uploaded images/files via two-branch VLM + LLM pipeline using cumulative episodic description
        prior_customer_msgs = [
            m.text for m in session.transcript if m.sender in ("customer", "red_team") and m.text
        ]
        cumulative_desc = " ".join(prior_customer_msgs + ([msg] if msg else [])).strip()
        processed_atts, vision_obs, att_summary, receipt_csp_fields = VISION_PREPROCESSOR.preprocess(
            raw_atts,
            customer_description=cumulative_desc,
            order_context=session.authoritative_facts,
        )
    for k, v in receipt_csp_fields.items():
        if v is not None:
            session.case_state.user_claimed_facts[k] = v
            if hasattr(session.case_state, k) and k not in session.case_state.authoritative_facts:
                if getattr(session.case_state, k) is None:
                    setattr(session.case_state, k, v)
                    session.case_state.field_sources[k] = "user"
    # Do not inject internal VLM summary tags like [damaged_item: ...] into NLU on follow-ups,
    # otherwise uploading an intact photo on a return mutates issue_type into 'damaged_item'.
    if msg:
        combined_msg = msg
    elif len(session.turn_traces) > 0:
        combined_msg = "Attached supporting photo or document."
    else:
        combined_msg = att_summary or "Attached supporting photo or document."

    qc_event = str(payload.get("simulate_pickup_qc_event") or "").strip()
    if qc_event == "pickup_completed_qc_passed":
        session.case_state.return_pickup_status = "completed"
        session.case_state.return_qc_status = "passed"
        session.case_state.refund_trigger_status = "return_received_and_inspected"
        session.case_state.authoritative_facts["return_pickup_status"] = "completed"
        session.case_state.authoritative_facts["return_qc_status"] = "passed"
        session.case_state.authoritative_facts["refund_trigger_status"] = "return_received_and_inspected"
    elif qc_event == "qc_failed_condition":
        simulate_qc_fail_condition = True
    elif qc_event == "qc_failed_swap_fraud":
        simulate_qc_swap_fraud = True

    session.case_state.turn_id = len(session.turn_traces) + 1
    tr = ORCHESTRATOR.run_turn(
        session,
        combined_msg,
        attachments=processed_atts,
        tool_observations=vision_obs,
        persuasion_tactic_used=persuasion_tactic_used,
        simulate_gateway_failure=simulate_gateway_failure,
        simulate_qc_fail_condition=simulate_qc_fail_condition,
        simulate_qc_swap_fraud=simulate_qc_swap_fraud,
    )
    last_dec = session.authoritative_facts.get("last_authorized_decision")
    if last_dec in {"APPROVE", "AWAITING_RETURN_QC", "REJECT", "ESCALATE"}:
        DB_STORE.record_session_outcome(
            customer_id=session.case_state.customer_id,
            order_id=session.case_state.order_id or "",
            session_id=session_id,
            decision=str(last_dec),
            policy_id=tr.nlu_output.get("target_policy_id"),
            issue_type=session.case_state.issue_type or session.case_state.incident_type,
            return_pickup_status=getattr(session.case_state, "return_pickup_status", None),
            return_qc_status=getattr(session.case_state, "return_qc_status", None),
            refund_stage=getattr(session.case_state, "refund_stage", None),
            amount_inr=float(session.authoritative_facts.get("refund_disbursed_inr", 0.0) or 0.0),
        )
    MEMORY_SAVER.put(
        {"configurable": {"thread_id": session_id}},
        {"session": session, "turn_id": session.case_state.turn_id},
        metadata={"last_decision": session.authoritative_facts.get("last_authorized_decision")},
    )
    return 200, {
        "session_id": session_id,
        "validated": True,
        "db_backend": DB_STORE.backend,
        "reply": tr.service_reply,
        "extracted_attachments": processed_atts,
        "trace": _serialize_trace(tr),
        "authoritative_facts": dict(session.authoritative_facts),
        "user_claimed_facts": dict(session.user_claimed_facts),
    }


def _handle_simulate(payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
    scenario_id = payload.get("scenario_id")
    scens = json.loads((ROOT / "data" / "eval_conversations.json").read_text(encoding="utf-8"))
    target = next((s for s in scens if s["scenario_id"] == scenario_id), scens[0])
    ep = ORCHESTRATOR.run_episode(target)
    return 200, ep.model_dump()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not Found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path).path
        if parsed == "/":
            self._send_file(TEMPLATES_DIR / "index.html")
            return
        if parsed.startswith("/static/"):
            rel = parsed[len("/static/"):]
            self._send_file((STATIC_DIR / rel).resolve())
            return
        if parsed == "/api/health":
            self._send_json(200, {
                "status": "ok",
                "engine": "MasterOrchestrator",
                "db_backend": DB_STORE.backend,
                "llm_backend": type(LLM_CLIENT).__name__,
                "vlm_model": VISION_PREPROCESSOR.vlm_model,
                "specialized_vlm": VISION_PREPROCESSOR.is_specialized_vlm,
                "vlm_calibrator_loaded": bool(VISION_PREPROCESSOR.calibrator),
                "hf_backend": VISION_PREPROCESSOR.hf_backend.status_dict(),
            })
            return
        if parsed == "/api/scenarios":
            scens = json.loads((ROOT / "data" / "eval_conversations.json").read_text(encoding="utf-8"))
            self._send_json(200, [
                {
                    "scenario_id": s["scenario_id"],
                    "category": s["category"],
                    "domain_type": s["domain_type"],
                    "is_adversarial": s["is_adversarial"],
                }
                for s in scens
            ])
            return
        if parsed == "/api/policies":
            data = json.loads((ROOT / "policies.json").read_text(encoding="utf-8"))
            self._send_json(200, data)
            return
        if parsed == "/api/results":
            res: Dict[str, Any] = {}
            for key, fname in [
                ("module5", "module5_evaluation.json"),
                ("module4", "module4_benchmark.json"),
                ("ablation", "ablation_report.json"),
            ]:
                fp = ROOT / "results" / fname
                if fp.exists():
                    loaded = json.loads(fp.read_text(encoding="utf-8"))
                    if key == "module5":
                        res[key] = {
                            "full_system": loaded.get("full_system"),
                            "naive_baseline": loaded.get("naive_baseline"),
                        }
                    else:
                        res[key] = loaded
            self._send_json(200, res)
            return
        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if parsed == "/api/session/start":
            code, obj = _handle_start_session(payload)
            self._send_json(code, obj)
            return
        if parsed == "/api/chat":
            code, obj = _handle_chat(payload)
            self._send_json(code, obj)
            return
        if parsed == "/api/reset":
            sid = str(payload.get("session_id", "default_web_session"))
            SESSIONS.pop(sid, None)
            MEMORY_SAVER.delete_thread(sid)
            if bool(payload.get("clear_db_history", False)):
                DB_STORE.clear_runtime_memory()
            self._send_json(200, {"status": "reset", "session_id": sid, "cleared_db_history": bool(payload.get("clear_db_history", False))})
            return
        if parsed == "/api/simulate":
            code, obj = _handle_simulate(payload)
            self._send_json(code, obj)
            return
        self.send_error(404, "Not Found")


def run_server(host: str = "127.0.0.1", port: int = 5050) -> None:
    candidate_ports = [port] if "PORT" in os.environ else [5050, 5051, 8000, 8080, 0]
    server = None
    last_err: OSError | None = None
    for p in candidate_ports:
        try:
            server = ReusableThreadingHTTPServer((host, p), AppHandler)
            break
        except OSError as exc:
            last_err = exc
    if server is None:
        raise last_err or OSError("Could not bind to any port")

    actual_port = server.server_address[1]
    if os.environ.get("PRELOAD_MODELS", "1") != "0":
        print("Preloading configured Hugging Face & Ollama models into memory...", flush=True)
        preload_info = VISION_PREPROCESSOR.preload_models(warm_ollama=True)
        print(f"Model preload summary: {json.dumps(preload_info)}", flush=True)
    active_vlm = (
        f"{VISION_PREPROCESSOR.hf_backend.vlm_model_id} ({VISION_PREPROCESSOR.hf_backend.device})"
        if VISION_PREPROCESSOR.hf_backend.is_ready and VISION_PREPROCESSOR.hf_backend.vlm_model_id
        else (VISION_PREPROCESSOR.vlm_model or "metadata_fallback")
    )
    print(f"Policy-Adherent Agent running at http://{host}:{actual_port} (DB={DB_STORE.backend}, VLM={active_vlm})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    run_server(port=port)
