# Module 1 — Static Policy Graph (G_P)
# =======================================
# Loads policies.json (v2.0 Nugget-style policy graph) into a directed graph
# with typed nodes (Policy, Constraint, ApprovalTier, Action, Alternative, Field)
# and typed edges (HAS_CONSTRAINT, REQUIRES_CHECK, ON_APPROVE_TRIGGERS,
# FALLBACK_TO, ON_EXCEPTION_TRIGGERS, DEPENDS_ON_FIELD).

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from module1.schemas import GraphEdge, GraphNode


class PolicyClause:
    """A single clause within a policy, containing the constraints that must hold."""

    def __init__(
        self,
        clause_id: str,
        description: str,
        constraints: List[Dict[str, Any]],
        priority: int = 1,
    ):
        self.clause_id = clause_id
        self.description = description
        self.constraints = constraints
        self.priority = priority

    def __repr__(self) -> str:
        return f"PolicyClause({self.clause_id}: {self.description})"


class Policy:
    """A complete policy with clauses, graph edges, actions, and alternatives."""

    def __init__(
        self,
        policy_id: str,
        name: str,
        description: str,
        clauses: List[PolicyClause],
        policy_type: str = "",
        category: str = "",
        possible_actions: Optional[List[str]] = None,
        graph_edges: Optional[Dict[str, List[str]]] = None,
        post_execution_checks: Optional[List[str]] = None,
        alternatives_on_violation: Optional[List[str]] = None,
        approval_tiers: Optional[Dict[str, Any]] = None,
    ):
        self.policy_id = policy_id
        self.name = name
        self.description = description
        self.policy_type = policy_type or category
        self.category = category or policy_type
        self.possible_actions = possible_actions or []
        self.graph_edges = graph_edges or {
            "requires_checks": [],
            "on_approve_triggers": [],
            "fallback_policies": [],
            "on_exception_triggers": [],
        }
        self.post_execution_checks = post_execution_checks or []
        self.alternatives_on_violation = alternatives_on_violation or []
        self.approval_tiers = approval_tiers or {}
        self.clauses = {c.clause_id: c for c in clauses}

    def get_clause(self, clause_id: str) -> Optional[PolicyClause]:
        return self.clauses.get(clause_id)

    def get_all_constraints(self) -> List[Dict[str, Any]]:
        all_constraints = []
        for clause in self.clauses.values():
            for constraint in clause.constraints:
                all_constraints.append({**constraint, "_clause_id": clause.clause_id})
        return all_constraints


def extract_referenced_fields(expr: Any) -> List[str]:
    """Recursively extract all variable field names referenced in a constraint AST."""
    fields_found: List[str] = []
    if isinstance(expr, dict):
        if "field" in expr and isinstance(expr["field"], str):
            fields_found.append(expr["field"])
        for v in expr.values():
            fields_found.extend(extract_referenced_fields(v))
    elif isinstance(expr, list):
        for item in expr:
            fields_found.extend(extract_referenced_fields(item))
    # Preserve order while deduplicating
    seen: Set[str] = set()
    unique: List[str] = []
    for f in fields_found:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return unique


class PolicyGraph:
    """
    Static directed Policy Knowledge Graph (G_P) built from policies.json.

    Node types: Policy, Constraint, ApprovalTier, Action, Alternative, Field
    Edge types: HAS_CONSTRAINT, REQUIRES_CHECK, ON_APPROVE_TRIGGERS,
                FALLBACK_TO, ON_EXCEPTION_TRIGGERS, DEPENDS_ON_FIELD
    """

    EDGE_KEY_TO_TYPE = {
        "requires_checks": "REQUIRES_CHECK",
        "on_approve_triggers": "ON_APPROVE_TRIGGERS",
        "fallback_policies": "FALLBACK_TO",
        "on_exception_triggers": "ON_EXCEPTION_TRIGGERS",
    }

    def __init__(self, source_path: Optional[str] = None):
        self.source_path = Path(source_path) if source_path else (
            Path(__file__).resolve().parent.parent / "policies.json"
        )
        self.metadata: Dict[str, Any] = {}
        self.global_thresholds: Dict[str, Any] = {}
        self.evaluation_statuses: List[str] = []
        self.policies: Dict[str, Policy] = {}          # keyed by policy_id
        self.policies_by_type: Dict[str, Policy] = {}  # keyed by normalized type/intent
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self.out_adj: Dict[str, List[GraphEdge]] = {}
        self.in_adj: Dict[str, List[GraphEdge]] = {}
        self._load_policies()

    def _add_node(self, node_id: str, node_type: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        if node_id not in self.nodes:
            self.nodes[node_id] = GraphNode(
                node_id=node_id,
                node_type=node_type,
                attributes=attributes or {},
            )
            self.out_adj.setdefault(node_id, [])
            self.in_adj.setdefault(node_id, [])

    def _add_edge(self, source: str, target: str, edge_type: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        edge = GraphEdge(source=source, target=target, edge_type=edge_type, attributes=attributes or {})
        self.edges.append(edge)
        self.out_adj.setdefault(source, []).append(edge)
        self.in_adj.setdefault(target, []).append(edge)

    def _load_policies(self) -> None:
        data = json.loads(self.source_path.read_text(encoding="utf-8"))
        self.metadata = {
            key: value
            for key, value in data.items()
            if key not in {"policies", "evaluation_statuses"}
        }
        self.global_thresholds = data.get("global_thresholds", {})
        self.evaluation_statuses = data.get("evaluation_statuses", [])
        raw_policies = data.get("policies")
        if not isinstance(raw_policies, list) or not raw_policies:
            raise ValueError(f"No policies found in {self.source_path}.")

        # First pass: create Policy, Constraint, ApprovalTier, Action, Alternative, Field nodes
        for raw in raw_policies:
            pid = raw.get("policy_id")
            if not pid:
                raise ValueError("Policy entry missing policy_id.")

            # Support v2 (eligibility_constraints) and v1 fallback (constraints)
            constraints = raw.get("eligibility_constraints")
            if constraints is None:
                constraints = raw.get("constraints", [])

            category = raw.get("category", raw.get("type", ""))
            graph_edges = raw.get("graph_edges", {
                "requires_checks": [],
                "on_approve_triggers": [],
                "fallback_policies": [],
                "on_exception_triggers": [],
            })

            clauses: List[PolicyClause] = []
            for c in constraints:
                cid = c.get("constraint_id")
                if not cid:
                    raise ValueError(f"Constraint in {pid} missing constraint_id.")
                clauses.append(PolicyClause(
                    clause_id=cid,
                    description=c.get("description", cid),
                    constraints=[c],
                    priority=2 if c.get("severity") == "hard" else 1,
                ))

            policy = Policy(
                policy_id=pid,
                name=raw.get("name", pid),
                description=raw.get("description", ""),
                clauses=clauses,
                policy_type=pid.lower(),
                category=category,
                possible_actions=raw.get("possible_actions", []),
                graph_edges=graph_edges,
                post_execution_checks=raw.get("post_execution_checks", []),
                alternatives_on_violation=raw.get("alternatives_on_violation", []),
                approval_tiers=raw.get("approval_tiers", {}),
            )
            self.policies[pid] = policy
            self.policies_by_type[pid] = policy
            self.policies_by_type[pid.lower()] = policy

            self._add_node(pid, "Policy", {"name": policy.name, "category": category})

            for c in constraints:
                cid = c["constraint_id"]
                self._add_node(cid, "Constraint", {
                    "severity": c.get("severity", "hard"),
                    "manipulable": bool(c.get("manipulable", False)),
                    "description": c.get("description", ""),
                    "policy_id": pid,
                })
                self._add_edge(pid, cid, "HAS_CONSTRAINT")

                for field_name in extract_referenced_fields(c):
                    fnode = f"FIELD:{field_name}"
                    self._add_node(fnode, "Field", {"field_name": field_name})
                    self._add_edge(cid, fnode, "DEPENDS_ON_FIELD")

            if isinstance(policy.approval_tiers, dict):
                for tier_name, tier_cfg in policy.approval_tiers.items():
                    tnode = f"TIER:{pid}:{tier_name}"
                    self._add_node(tnode, "ApprovalTier", {"tier": tier_name, "config": tier_cfg})
                    self._add_edge(pid, tnode, "HAS_APPROVAL_TIER")
            elif isinstance(policy.approval_tiers, list):
                for idx, tier_cfg in enumerate(policy.approval_tiers):
                    tier_name = (
                        tier_cfg.get("tier") or tier_cfg.get("tier_id") or f"tier_{idx}"
                        if isinstance(tier_cfg, dict)
                        else str(tier_cfg)
                    )
                    tnode = f"TIER:{pid}:{tier_name}"
                    self._add_node(tnode, "ApprovalTier", {"tier": tier_name, "config": tier_cfg})
                    self._add_edge(pid, tnode, "HAS_APPROVAL_TIER")

            for act in policy.possible_actions:
                anode = f"ACTION:{act}"
                self._add_node(anode, "Action", {"action": act})
                self._add_edge(pid, anode, "ALLOWS_ACTION")

            for alt in policy.alternatives_on_violation:
                altnode = f"ALT:{alt}"
                self._add_node(altnode, "Alternative", {"alternative": alt})
                self._add_edge(pid, altnode, "HAS_ALTERNATIVE")

        # Second pass: inter-policy graph_edges
        for pid, policy in self.policies.items():
            for edge_key, edge_type in self.EDGE_KEY_TO_TYPE.items():
                for target_pid in policy.graph_edges.get(edge_key, []):
                    if target_pid in self.policies:
                        self._add_edge(pid, target_pid, edge_type)

    def get_neighbors(
        self,
        node_id: str,
        edge_types: Optional[Set[str]] = None,
    ) -> List[Tuple[str, str]]:
        """Return list of (target_node_id, edge_type) from node_id."""
        results: List[Tuple[str, str]] = []
        for edge in self.out_adj.get(node_id, []):
            if edge_types is None or edge.edge_type in edge_types:
                results.append((edge.target, edge.edge_type))
        return results

    def get_policy_by_id(self, policy_id: str) -> Optional[Policy]:
        return self.policies.get(policy_id)

    def resolve_intent_to_policy_id(self, intent: str) -> str:
        intent_norm = intent.strip().upper()
        if intent_norm in self.policies:
            return intent_norm
        aliases = {
            "REFUND": "P_REFUND",
            "REFUND_REQUEST": "P_REFUND",
            "RETURN": "P_RETURN",
            "RETURN_REQUEST": "P_RETURN",
            "CANCEL": "P_CANCELLATION",
            "CANCELLATION": "P_CANCELLATION",
            "EXCHANGE": "P_EXCHANGE",
            "REPLACE": "P_EXCHANGE",
            "SWAP": "P_EXCHANGE",
            "MISSING_ITEM": "P_ITEM_QUALITY_OR_MISSING",
            "MISSING_ITEM_REFUND": "P_ITEM_QUALITY_OR_MISSING",
            "DAMAGED_ITEM": "P_ITEM_QUALITY_OR_MISSING",
            "DAMAGED_ITEM_REFUND": "P_ITEM_QUALITY_OR_MISSING",
            "DEFECTIVE_ITEM": "P_ITEM_QUALITY_OR_MISSING",
            "ITEM_QUALITY": "P_ITEM_QUALITY_OR_MISSING",
            "DELIVERY_DISPUTE": "P_DELIVERY_DISPUTE",
            "DNR": "P_DELIVERY_DISPUTE",
            "WARRANTY": "P_WARRANTY",
            "WARRANTY_CLAIM": "P_WARRANTY",
            "INSURANCE": "P_INSURANCE",
            "INSURANCE_CLAIM": "P_INSURANCE",
            "ORDER_MODIFICATION": "P_ORDER_MODIFICATION",
            "MODIFY_ORDER": "P_ORDER_MODIFICATION",
            "EXCEPTION": "P_EXCEPTION_AND_ESCALATION",
            "EXCEPTION_ESCALATION": "P_EXCEPTION_AND_ESCALATION",
            "ESCALATE": "P_EXCEPTION_AND_ESCALATION",
        }
        return aliases.get(intent_norm, "P_REFUND")

    def search_applicable_policies(self, intent: str) -> List[Policy]:
        """Backward-compatible helper returning the primary matching Policy."""
        pid = self.resolve_intent_to_policy_id(intent)
        p = self.policies.get(pid)
        return [p] if p else []

    def search_relevant_constraints(self, policies: List[Policy]) -> List[Dict[str, Any]]:
        results = []
        for policy in policies:
            for constraint in policy.get_all_constraints():
                results.append({
                    **constraint,
                    "_policy_id": policy.policy_id,
                    "_policy_type": policy.policy_type,
                })
        return results

    def get_all_policies(self) -> List[Policy]:
        return list(self.policies.values())

    def to_serializable_subgraph(self, policy_ids: List[str]) -> Dict[str, Any]:
        """Export a clean dict view of the subgraph for debugging/visualization."""
        pid_set = set(policy_ids)
        sub_nodes = [
            n.model_dump()
            for n in self.nodes.values()
            if n.node_id in pid_set or n.attributes.get("policy_id") in pid_set
        ]
        sub_edges = [
            e.model_dump()
            for e in self.edges
            if e.source in pid_set and (e.target in pid_set or e.edge_type == "HAS_CONSTRAINT")
        ]
        return {"nodes": sub_nodes, "edges": sub_edges}
