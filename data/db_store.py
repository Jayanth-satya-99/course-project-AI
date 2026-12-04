"""
Unified Database Store (data/db_store.py)
========================================
Connects to MongoDB (via pymongo if installed and reachable) with automatic
fallback to data/mock_db.json. Never hardcodes customer/order facts in code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
    ):
        self.mock_db_path = Path(mock_db_path) if mock_db_path else (
            Path(__file__).resolve().parent / "mock_db.json"
        )
        self.fallback_data: Dict[str, Any] = (
            json.loads(self.mock_db_path.read_text(encoding="utf-8"))
            if self.mock_db_path.exists()
            else {}
        )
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
        if self.mongo_db is not None:
            doc = self.mongo_db["orders"].find_one({"order_id": order_id}, {"_id": 0})
            if doc:
                return doc
        return self.fallback_data.get("orders", {}).get(order_id)

    def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        if self.mongo_db is not None:
            doc = self.mongo_db["customers"].find_one({"customer_id": customer_id}, {"_id": 0})
            if doc:
                return doc
        return self.fallback_data.get("customers", {}).get(customer_id)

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

        bundle = {
            "customer_id": cid,
            "order_id": oid,
            "customer": cust,
            "order": order,
            "payment": self.fallback_data.get("payments", {}).get(oid),
            "previous_claims": self.fallback_data.get("previous_claims", {}).get(oid, []),
            "prior_decisions": self.fallback_data.get("prior_decisions", {}).get(cid, []),
            "fulfillment_log": self.fallback_data.get("fulfillment_logs", {}).get(oid),
            "external_verification": self.fallback_data.get("external_verifications", {}).get(oid),
        }
        return True, "Validated", bundle
