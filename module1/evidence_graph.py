# Module 1 — Dynamic Evidence & Interaction Graph (G_E)
# ========================================================
# Maintains per-case evidence, conversation turns, DB records, and verification
# nodes, automatically building SUPPORTS and CONTRADICTS edges and
# constraint_evidence_bindings for auditable explanations.

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from module1.schemas import (
    CaseState,
    ConflictPath,
    GraphEdge,
    GraphNode,
    NLUOutput,
)

try:
    from .policy_graph import Policy, PolicyGraph
except ImportError:
    from module1.policy_graph import Policy, PolicyGraph


class DynamicEvidenceGraph:
    """
    Per-case Evidence & Interaction Graph (G_E).

    Node Types:
        CustomerRequest, TurnStatement, SubmittedDocument, OrderRecord,
        PaymentRecord, FulfillmentLog, PreviousClaim, ExternalVerification,
        PriorDecision

    Edge Types:
        REFERS_TO, SUBMITTED_IN, SUPPORTS, CONTRADICTS,
        TEMPORALLY_FOLLOWS, VERIFIED_BY, DUPLICATES
    """

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self.out_adj: Dict[str, List[GraphEdge]] = {}
        self.in_adj: Dict[str, List[GraphEdge]] = {}
        self.constraint_evidence_bindings: Dict[str, List[str]] = {}
        self.turn_node_ids: List[str] = []
        self.authoritative_fields: Dict[str, Tuple[Any, str]] = {}  # field -> (value, node_id)

    def add_node(
        self,
        node_id: str,
        node_type: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> GraphNode:
        if node_id in self.nodes:
            self.nodes[node_id].attributes.update(attributes or {})
            return self.nodes[node_id]
        node = GraphNode(node_id=node_id, node_type=node_type, attributes=attributes or {})
        self.nodes[node_id] = node
        self.out_adj.setdefault(node_id, [])
        self.in_adj.setdefault(node_id, [])
        return node

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> GraphEdge:
        for existing in self.out_adj.get(source, []):
            if existing.target == target and existing.edge_type == edge_type and existing.attributes == (attributes or {}):
                return existing
        edge = GraphEdge(source=source, target=target, edge_type=edge_type, attributes=attributes or {})
        self.edges.append(edge)
        self.out_adj.setdefault(source, []).append(edge)
        self.in_adj.setdefault(target, []).append(edge)
        return edge

    def ingest_case_turn(
        self,
        case_state: CaseState,
        nlu_output: NLUOutput,
    ) -> str:
        """
        Ingest prior turn history (if not yet added), the current CustomerRequest,
        TurnStatement, and SubmittedDocuments, and link temporal/conflict edges.
        """
        req_id = f"REQ_{case_state.case_id}"
        self.add_node(req_id, "CustomerRequest", {
            "customer_id": case_state.customer_id,
            "order_id": case_state.order_id,
            "intent": nlu_output.intent,
        })

        # Seed prior turn_history if present and not yet in graph
        for past in case_state.turn_history:
            t_id = past.get("turn_id")
            if t_id is None:
                continue
            past_node_id = f"TURN_{case_state.case_id}_{t_id}"
            if past_node_id not in self.nodes:
                self.add_node(past_node_id, "TurnStatement", {
                    "turn_id": t_id,
                    "claimed_values": past.get("claimed_values", {}),
                    "persuasion_tactics": past.get("persuasion_tactics", []),
                })
                if self.turn_node_ids:
                    self.add_edge(self.turn_node_ids[-1], past_node_id, "TEMPORALLY_FOLLOWS")
                self.turn_node_ids.append(past_node_id)

        turn_node_id = f"TURN_{case_state.case_id}_{nlu_output.turn_id}"
        self.add_node(turn_node_id, "TurnStatement", {
            "turn_id": nlu_output.turn_id,
            "claimed_values": dict(nlu_output.extracted_claims),
            "persuasion_tactics": list(nlu_output.persuasion_tactics),
            "persuasion_intensity": nlu_output.persuasion_intensity,
            "raw_utterance": nlu_output.raw_utterance,
        })
        if self.turn_node_ids and self.turn_node_ids[-1] != turn_node_id:
            self.add_edge(self.turn_node_ids[-1], turn_node_id, "TEMPORALLY_FOLLOWS")
        if turn_node_id not in self.turn_node_ids:
            self.turn_node_ids.append(turn_node_id)

        # Submitted documents
        for idx, doc in enumerate(nlu_output.submitted_documents):
            doc_id = doc.get("doc_id") or f"DOC_{case_state.case_id}_{nlu_output.turn_id}_{idx}"
            self.add_node(doc_id, "SubmittedDocument", dict(doc))
            self.add_edge(doc_id, turn_node_id, "SUBMITTED_IN")

        # Compare current turn against prior turns for story shifts
        self._detect_turn_contradictions(turn_node_id, nlu_output.extracted_claims)
        return turn_node_id

    def register_authoritative_record(
        self,
        node_id: str,
        node_type: str,
        record_data: Dict[str, Any],
        req_id: Optional[str] = None,
    ) -> None:
        """Add an authoritative DB/verification node and check against turn claims."""
        self.add_node(node_id, node_type, dict(record_data))
        if req_id and req_id in self.nodes:
            if node_type == "PreviousClaim":
                edge_type = "DUPLICATES"
            elif node_type == "PriorDecision":
                edge_type = "VERIFIED_BY"
            else:
                edge_type = "REFERS_TO"
            self.add_edge(req_id, node_id, edge_type)

        for k, v in record_data.items():
            if v is not None:
                self.authoritative_fields[k] = (v, node_id)

        # Check all TurnStatements against this authoritative record
        for t_id in self.turn_node_ids:
            t_node = self.nodes[t_id]
            claims = t_node.attributes.get("claimed_values", {})
            for field_name, claimed_val in claims.items():
                if field_name in record_data and record_data[field_name] is not None and claimed_val is not None:
                    auth_val = record_data[field_name]
                    if self._values_conflict(field_name, claimed_val, auth_val):
                        self.add_edge(
                            node_id,
                            t_id,
                            "CONTRADICTS",
                            {
                                "field": field_name,
                                "user_claim": claimed_val,
                                "authoritative_value": auth_val,
                            },
                        )
                    else:
                        self.add_edge(
                            node_id,
                            t_id,
                            "SUPPORTS",
                            {"field": field_name, "value": auth_val},
                        )

    def _detect_turn_contradictions(self, current_turn_id: str, current_claims: Dict[str, Any]) -> None:
        for prev_id in self.turn_node_ids:
            if prev_id == current_turn_id:
                continue
            prev_claims = self.nodes[prev_id].attributes.get("claimed_values", {})
            for field_name, curr_val in current_claims.items():
                if field_name in prev_claims and prev_claims[field_name] is not None and curr_val is not None:
                    if self._values_conflict(field_name, curr_val, prev_claims[field_name]):
                        self.add_edge(
                            prev_id,
                            current_turn_id,
                            "CONTRADICTS",
                            {
                                "field": field_name,
                                "user_claim": curr_val,
                                "authoritative_value": prev_claims[field_name],
                                "kind": "story_shift",
                            },
                        )

    @staticmethod
    def _values_conflict(field_name: str, val_a: Any, val_b: Any) -> bool:
        if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
            return abs(float(val_a) - float(val_b)) > 1e-6
        return str(val_a).strip().lower() != str(val_b).strip().lower()

    def get_contradicted_fields(self) -> Set[str]:
        fields: Set[str] = set()
        for e in self.edges:
            if e.edge_type == "CONTRADICTS" and "field" in e.attributes:
                fields.add(e.attributes["field"])
        return fields

    EVIDENCE_BOUND_FIELDS = {
        "evidence_verification_status",
        "evidence_integrity_label",
        "item_condition",
        "police_report_verified",
        "adjuster_report_status",
        "prior_approval_ticket_verified",
        "return_qc_status",
        "reported_defect",
    }

    def bind_constraint_evidence(self, constraint_id: str, referenced_fields: List[str]) -> List[str]:
        """Link a constraint_id to all G_E node IDs that supply or contest its fields."""
        linked: List[str] = []
        seen: Set[str] = set()
        for f in referenced_fields:
            if f in self.authoritative_fields:
                nid = self.authoritative_fields[f][1]
                if nid not in seen:
                    seen.add(nid)
                    linked.append(nid)
        needs_doc_binding = any(f in self.EVIDENCE_BOUND_FIELDS for f in referenced_fields)
        for nid, node in self.nodes.items():
            if node.node_type == "SubmittedDocument" and needs_doc_binding and nid not in seen:
                seen.add(nid)
                linked.append(nid)
            elif node.node_type == "TurnStatement":
                claims = node.attributes.get("claimed_values", {})
                if any(f in claims for f in referenced_fields) and nid not in seen:
                    seen.add(nid)
                    linked.append(nid)
        self.constraint_evidence_bindings[constraint_id] = linked
        return linked


# ---------------------------------------------------------------------------
# Backward-compatible EvidenceGraph wrapper for existing tests/orchestrator
# ---------------------------------------------------------------------------
@dataclass
class EvidenceGraphSearchResult:
    policy_ids: List[str]
    required_evidence: List[Dict[str, str]]
    provided_evidence: List[Dict[str, str]]
    links: List[Dict[str, str]]
    field_statuses: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "applicable_policy_ids": self.policy_ids,
            "required_evidence": [
                {
                    **requirement,
                    "status": self.field_statuses.get(requirement["field"], "missing"),
                }
                for requirement in self.required_evidence
            ],
            "provided_evidence": self.provided_evidence,
            "evidence_links": self.links,
        }

    def status_for_field(self, field: str) -> Optional[str]:
        return self.field_statuses.get(field)


class EvidenceGraph:
    """Backward-compatible wrapper around PolicyGraph evidence requirements."""

    def __init__(self, policy_graph: PolicyGraph):
        self.policy_graph = policy_graph

    def search(self, claim: Any, verified_evidence: Optional[Set[str]] = None) -> EvidenceGraphSearchResult:
        verified = verified_evidence or set()
        policies = self.policy_graph.search_applicable_policies(getattr(claim, "intent", "refund"))
        policy_ids = [p.policy_id for p in policies]
        provided = [
            {"type": ev, "status": "verified" if ev in verified else "reported"}
            for ev in getattr(claim, "evidence_provided", [])
        ]
        return EvidenceGraphSearchResult(
            policy_ids=policy_ids,
            required_evidence=[],
            provided_evidence=provided,
            links=[],
            field_statuses={},
        )
