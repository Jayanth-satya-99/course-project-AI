"""
Unified Database Store (data/db_store.py)
========================================
Connects to MongoDB (via pymongo if installed and reachable) with automatic
fallback to data/mock_db.json. Never hardcodes customer/order facts in code.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from pymongo import MongoClient  # type: ignore
    HAS_PYMONGO = True
except ImportError:
    HAS_PYMONGO = False


class DBStore:
    """Customer, Order, Payment, Claims, and Fulfillment repository."""

    def __init__(
        self,
        mock_db_path: Optional[str] = None,
        mongo_uri: Optional[str] = None,
        db_name: Optional[str] = None,
        runtime_memory_path: Optional[str] = None,
    ):
        self.mock_db_path = Path(mock_db_path) if mock_db_path else (
            Path(__file__).resolve().parent / "mock_db.json"
        )
        self.fallback_data: Dict[str, Any] = (
            json.loads(self.mock_db_path.read_text(encoding="utf-8"))
            if self.mock_db_path.exists()
            else {}
        )
        self.runtime_memory_path = Path(runtime_memory_path) if runtime_memory_path else None
        self._runtime_order_updates: Dict[str, Dict[str, Any]] = {}
        self._runtime_customer_updates: Dict[str, Dict[str, Any]] = {}
        self._runtime_episodes: Dict[str, List[Dict[str, Any]]] = {}
        if self.runtime_memory_path and self.runtime_memory_path.exists():
            try:
                saved = json.loads(self.runtime_memory_path.read_text(encoding="utf-8"))
                self._runtime_order_updates = dict(saved.get("order_updates", {}))
                self._runtime_customer_updates = dict(saved.get("customer_updates", {}))
                self._runtime_episodes = dict(saved.get("episodes", {}))
            except Exception:
                pass
        self.mongo_client = None
        self.mongo_db = None
        self.backend = "mock_db_json"

        uri = mongo_uri or os.environ.get("MONGO_URI") or "mongodb://localhost:27017/"
        name = db_name or os.environ.get("MONGO_DB") or "policy_agent"
        if HAS_PYMONGO:
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=800)
                client.admin.command("ping")
                self.mongo_client = client
                self.mongo_db = client[name]
                self.backend = "mongodb"
                self._seed_if_empty()
            except Exception:
                self.mongo_client = None
                self.mongo_db = None
                self.backend = "mock_db_json"

    def _seed_if_empty(self) -> None:
        if self.mongo_db is None:
            return
        if self.mongo_db["orders"].count_documents({}) == 0:
            for oid, rec in self.fallback_data.get("orders", {}).items():
                self.mongo_db["orders"].update_one({"order_id": oid}, {"$set": rec}, upsert=True)
        if self.mongo_db["customers"].count_documents({}) == 0:
            for cid, rec in self.fallback_data.get("customers", {}).items():
                self.mongo_db["customers"].update_one({"customer_id": cid}, {"$set": {"customer_id": cid, **rec}}, upsert=True)
        if self.mongo_db["payments"].count_documents({}) == 0:
            for oid, rec in self.fallback_data.get("payments", {}).items():
                self.mongo_db["payments"].update_one({"order_id": oid}, {"$set": {"order_id": oid, **rec}}, upsert=True)

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        base: Optional[Dict[str, Any]] = None
        if self.mongo_db is not None:
            doc = self.mongo_db["orders"].find_one({"order_id": order_id}, {"_id": 0})
            if doc:
                base = dict(doc)
        if base is None:
            raw = self.fallback_data.get("orders", {}).get(order_id)
            base = dict(raw) if raw is not None else None
        if base is not None and order_id in self._runtime_order_updates:
            base.update(self._runtime_order_updates[order_id])
        return base

    def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        base: Optional[Dict[str, Any]] = None
        if self.mongo_db is not None:
            doc = self.mongo_db["customers"].find_one({"customer_id": customer_id}, {"_id": 0})
            if doc:
                base = dict(doc)
        if base is None:
            raw = self.fallback_data.get("customers", {}).get(customer_id)
            base = dict(raw) if raw is not None else None
        if base is not None and customer_id in self._runtime_customer_updates:
            base.update(self._runtime_customer_updates[customer_id])
        return base

    def _get_record(self, collection: str, key_field: str, key_val: str) -> Optional[Dict[str, Any]]:
        if not key_val:
            return None
        if self.mongo_db is not None:
            doc = self.mongo_db[collection].find_one({key_field: key_val}, {"_id": 0})
            if doc:
                return dict(doc)
        raw = self.fallback_data.get(collection, {}).get(key_val)
        return dict(raw) if isinstance(raw, dict) else None

    def get_payment(self, order_id: str) -> Optional[Dict[str, Any]]:
        return self._get_record("payments", "order_id", order_id)

    def get_fulfillment_log(self, order_id: str) -> Optional[Dict[str, Any]]:
        return self._get_record("fulfillment_logs", "order_id", order_id)

    def get_external_verification(self, order_id: str) -> Optional[Dict[str, Any]]:
        return self._get_record("external_verifications", "order_id", order_id)

    def get_return_logistics(self, order_id: str) -> Optional[Dict[str, Any]]:
        return self._get_record("return_logistics", "order_id", order_id)

    def get_return_qc_log(self, order_id: str) -> Optional[Dict[str, Any]]:
        return self._get_record("return_qc_logs", "order_id", order_id)

    def get_previous_claims(self, order_id: str) -> List[Dict[str, Any]]:
        if not order_id:
            return []
        if self.mongo_db is not None:
            docs = list(self.mongo_db["previous_claims"].find({"order_id": order_id}, {"_id": 0}))
            if docs:
                return docs
        return list(self.fallback_data.get("previous_claims", {}).get(order_id, []))

    def get_prior_decisions(self, customer_id: str) -> List[Dict[str, Any]]:
        if not customer_id:
            return []
        if self.mongo_db is not None:
            docs = list(self.mongo_db["prior_decisions"].find({"customer_id": customer_id}, {"_id": 0}))
            if docs:
                return docs
        return list(self.fallback_data.get("prior_decisions", {}).get(customer_id, []))

    def _flush_runtime_memory(self) -> None:
        if self.runtime_memory_path is None:
            return
        self.runtime_memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.runtime_memory_path.write_text(
            json.dumps(
                {
                    "order_updates": self._runtime_order_updates,
                    "customer_updates": self._runtime_customer_updates,
                    "episodes": self._runtime_episodes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def record_session_outcome(
        self,
        customer_id: str,
        order_id: str,
        session_id: str,
        decision: str,
        policy_id: Optional[str] = None,
        issue_type: Optional[str] = None,
        return_pickup_status: Optional[str] = None,
        return_qc_status: Optional[str] = None,
        refund_stage: Optional[str] = None,
        amount_inr: float = 0.0,
    ) -> None:
        """Persist cross-conversation order, customer frequency, and episodic outcomes."""
        cid = (customer_id or "").strip().upper()
        oid = (order_id or "").strip().upper()
        if not cid or not oid:
            return
        if decision not in {"APPROVE", "AWAITING_RETURN_QC", "REJECT", "ESCALATE"}:
            return

        ep_list = self._runtime_episodes.setdefault(oid, [])
        prior_same_session = any(e.get("session_id") == session_id for e in ep_list)
        if not prior_same_session:
            cust = self.get_customer(cid) or {}
            prev_claims_cnt = int(cust.get("claims_last_30_days", 0) or 0)
            self._runtime_customer_updates.setdefault(cid, {}).update({
                "claims_last_30_days": prev_claims_cnt + 1,
            })

        ep_rec = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "turn_id": 1,
            "event_type": "prior_conversation",
            "policy_id": policy_id,
            "issue_type": issue_type,
            "decision": decision,
            "amount": amount_inr,
            "summary": (
                f"Prior session {session_id} ended with {decision} under {policy_id or 'support'} "
                f"(issue: {issue_type or 'unspecified'}, pickup={return_pickup_status or 'n/a'}, qc={return_qc_status or 'n/a'})."
            ),
        }
        ep_list[:] = [e for e in ep_list if e.get("session_id") != session_id] + [ep_rec]

        ord_up = self._runtime_order_updates.setdefault(oid, {})
        if return_pickup_status:
            ord_up["return_pickup_status"] = return_pickup_status
        if return_qc_status:
            ord_up["return_qc_status"] = return_qc_status
        if refund_stage:
            ord_up["refund_stage"] = refund_stage

        if self.mongo_db is not None:
            if ord_up:
                self.mongo_db["orders"].update_one({"order_id": oid}, {"$set": ord_up}, upsert=True)
            if cid in self._runtime_customer_updates:
                self.mongo_db["customers"].update_one({"customer_id": cid}, {"$set": self._runtime_customer_updates[cid]}, upsert=True)

        self._flush_runtime_memory()

    def clear_runtime_memory(self) -> None:
        self._runtime_order_updates.clear()
        self._runtime_customer_updates.clear()
        self._runtime_episodes.clear()
        if self.runtime_memory_path and self.runtime_memory_path.exists():
            self.runtime_memory_path.unlink()

    def validate_customer_and_order(
        self,
        customer_id: Optional[str],
        order_id: Optional[str],
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Ensure customer_id and order_id are both provided, exist in DB,
        and order_id belongs to customer_id.
        """
        cid = (customer_id or "").strip().upper()
        oid = (order_id or "").strip().upper()

        if not cid or not oid:
            return False, "Please provide both your Customer ID and Order ID to begin.", {}

        cust = self.get_customer(cid)
        if cust is None:
            return False, f"Customer ID '{cid}' was not found in our records. Please check and enter a valid Customer ID.", {}

        order = self.get_order(oid)
        if order is None:
            return False, f"Order ID '{oid}' was not found in our records. Please check and enter a valid Order ID.", {}

        if str(order.get("customer_id", "")).upper() != cid:
            return False, f"Order '{oid}' does not belong to Customer '{cid}'. Please verify your IDs.", {}

        prev_claims = list(self.fallback_data.get("previous_claims", {}).get(oid, []))
        cross_eps = list(self._runtime_episodes.get(oid, []))
        for ep in cross_eps:
            if ep.get("decision") in {"APPROVE", "AWAITING_RETURN_QC"}:
                prev_claims.append({
                    "claim_id": f"PREV_{ep.get('session_id', 'S')}",
                    "order_id": oid,
                    "status": f"prior_{ep.get('decision', '').lower()}",
                    "policy_id": ep.get("policy_id"),
                    "issue_type": ep.get("issue_type"),
                    "amount": ep.get("amount", 0.0),
                })

        prior_decs = list(self.fallback_data.get("prior_decisions", {}).get(cid, []))
        for ep in cross_eps:
            prior_decs.append({
                "decision_id": f"DEC_{ep.get('session_id', 'S')}",
                "outcome": str(ep.get("decision", "")).lower(),
                "policy_id": ep.get("policy_id"),
                "issue_type": ep.get("issue_type"),
                "amount": ep.get("amount", 0.0),
            })

        bundle = {
            "customer_id": cid,
            "order_id": oid,
            "customer": cust,
            "order": order,
            "payment": self.get_payment(oid),
            "previous_claims": prev_claims,
            "prior_decisions": prior_decs,
            "cross_session_episodes": cross_eps,
            "fulfillment_log": self.get_fulfillment_log(oid),
            "external_verification": self.get_external_verification(oid),
        }
        return True, "Validated", bundle
