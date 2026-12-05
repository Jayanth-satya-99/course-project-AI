# Module 1 — Classical Search Algorithms
# =========================================
# 1. BFS + Topological Ordering on PolicyGraph (G_P)
# 2. Uniform Cost Search (UCS) on EvidenceGraph (G_E) + Mock DB
# 3. DFS Conflict Path Search on EvidenceGraph (G_E)

from __future__ import annotations

import heapq
import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from module1.evidence_graph import DynamicEvidenceGraph
from module1.policy_graph import PolicyGraph, extract_referenced_fields
from module1.schemas import CaseState, ConflictPath, SearchTrace


class SearchEngine:
    """Deterministic classical search engine over G_P and G_E."""

    POLICY_TRAVERSAL_EDGES = {
        "REQUIRES_CHECK",
        "ON_APPROVE_TRIGGERS",
    }

    def __init__(self, policy_graph: PolicyGraph, mock_db_path: Optional[str] = None, db_store: Optional[Any] = None):
        self.policy_graph = policy_graph
        self.db_store = db_store
        self.mock_db_path = Path(mock_db_path) if mock_db_path else (
            Path(__file__).resolve().parent.parent / "data" / "mock_db.json"
        )
        self.mock_db: Dict[str, Any] = self._load_mock_db()

    def _load_mock_db(self) -> Dict[str, Any]:
        if self.mock_db_path.exists():
            return json.loads(self.mock_db_path.read_text(encoding="utf-8"))
        return {}

    # ------------------------------------------------------------------
    # 1. BFS + Topological Ordering on Policy Graph (G_P)
    # ------------------------------------------------------------------
    def retrieve_active_policies(self, target_policy_id: str) -> Tuple[List[str], List[str]]:
        """
        Run BFS from target_policy_id across REQUIRES_CHECK, ON_APPROVE_TRIGGERS,
        FALLBACK_TO, and ON_EXCEPTION_TRIGGERS, then topologically sort so
        guardrails (P_ABUSE_AND_EVIDENCE_INTEGRITY) and primary eligibility run
        before payout/escalation (P_REFUND, P_EXCEPTION_AND_ESCALATION).
        """
        if target_policy_id not in self.policy_graph.policies:
            target_policy_id = self.policy_graph.resolve_intent_to_policy_id(target_policy_id)
        if (
            target_policy_id in self.policy_graph.policies
            and getattr(self.policy_graph.policies[target_policy_id], "category", "") in {"guardrail", "escalation"}
            and "P_REFUND" in self.policy_graph.policies
        ):
            target_policy_id = "P_REFUND"

        visited: Set[str] = set()
        queue: deque[str] = deque([target_policy_id])
        bfs_order: List[str] = []

        while queue:
            pid = queue.popleft()
            if pid in visited or pid not in self.policy_graph.policies:
                continue
            visited.add(pid)
            bfs_order.append(pid)
            for neighbor, edge_type in self.policy_graph.get_neighbors(pid, self.POLICY_TRAVERSAL_EDGES):
                if edge_type == "ON_APPROVE_TRIGGERS" and neighbor == "P_EXCHANGE" and target_policy_id != "P_EXCHANGE":
                    continue
                if neighbor not in visited:
                    queue.append(neighbor)

        # Always include the abuse/integrity guardrail if present
        guardrail = "P_ABUSE_AND_EVIDENCE_INTEGRITY"
        if guardrail in self.policy_graph.policies and guardrail not in visited:
            visited.add(guardrail)
            bfs_order.append(guardrail)

        # Topological ordering:
        # Guardrail (P_ABUSE_AND_EVIDENCE_INTEGRITY) -> Primary -> Payout (P_REFUND) -> Escalation
        # Respect REQUIRES_CHECK (dependency must run before dependent)
        # and ON_APPROVE_TRIGGERS / ON_EXCEPTION_TRIGGERS (source runs before target).
        deps: Dict[str, Set[str]] = {pid: set() for pid in visited}
        for pid in visited:
            policy = self.policy_graph.policies[pid]
            for req in policy.graph_edges.get("requires_checks", []):
                if req in visited:
                    deps[pid].add(req)
            for trig in policy.graph_edges.get("on_approve_triggers", []):
                if trig in visited:
                    deps[trig].add(pid)
            for exc in policy.graph_edges.get("on_exception_triggers", []):
                if exc in visited:
                    deps[exc].add(pid)
            if pid != guardrail and guardrail in visited:
                deps[pid].add(guardrail)

        # Kahn's algorithm with deterministic category priority tie-breaker
        category_rank = {"guardrail": 0, "primary": 1, "resolution": 2, "escalation": 3}

        def _rank(p: str) -> Tuple[int, str]:
            cat = self.policy_graph.policies[p].category
            return (category_rank.get(cat, 2), p)

        in_degree = {pid: len(deps[pid]) for pid in visited}
        ready = sorted([pid for pid, deg in in_degree.items() if deg == 0], key=_rank)
        topo_order: List[str] = []

        while ready:
            curr = ready.pop(0)
            topo_order.append(curr)
            for other in visited:
                if curr in deps[other]:
                    deps[other].remove(curr)
                    in_degree[other] -= 1
                    if in_degree[other] == 0:
                        ready.append(other)
                        ready.sort(key=_rank)

        # Fallback if a cycle existed in edges
        for pid in bfs_order:
            if pid not in topo_order:
                topo_order.append(pid)

        return bfs_order, topo_order

    # ------------------------------------------------------------------
    # 2. Uniform Cost Search (UCS) on Evidence Graph + Mock DB
    # ------------------------------------------------------------------
    def ucs_retrieve_evidence(
        self,
        case_state: CaseState,
        evidence_graph: DynamicEvidenceGraph,
        active_policy_ids: List[str],
        cost_budget: int = 12,
    ) -> Tuple[CaseState, SearchTrace]:
        """
        Expand linked records ordered by verification cost & authority:
          Cost 1: internal order & payment DB
          Cost 2: previous claims & customer/ticket logs
          Cost 3: fulfillment logs (packing weight, OTP, rider GPS) & doc metadata
          Cost 5: external verification (carrier POD, police FIR, adjuster)
        """
        needed_fields: Set[str] = set()
        for pid in active_policy_ids:
            policy = self.policy_graph.get_policy_by_id(pid)
            if policy:
                for c in policy.get_all_constraints():
                    needed_fields.update(extract_referenced_fields(c))

        order_id = case_state.order_id
        customer_id = case_state.customer_id
        req_id = f"REQ_{case_state.case_id}"

        # Priority queue items: (cost, tie_idx, source_key, node_id, node_type, fetcher)
        pq: List[Tuple[int, int, str]] = []
        heapq.heappush(pq, (1, 0, "order_payment_db"))
        heapq.heappush(pq, (2, 1, "claims_and_tickets"))
        heapq.heappush(pq, (3, 2, "fulfillment_logs"))
        heapq.heappush(pq, (5, 3, "external_verification"))

        total_cost = 0
        nodes_expanded = 0
        retrieved_ids: List[str] = []
        expanded_order: List[Dict[str, Any]] = []
        stopped_reason = "queue_exhausted"

        def _missing_needed_count(cs: CaseState) -> int:
            vdict = cs.to_variable_dict()
            return sum(1 for f in needed_fields if vdict.get(f) is None)

        while pq:
            cost, _, step_name = heapq.heappop(pq)
            if _missing_needed_count(case_state) == 0:
                stopped_reason = "all_required_fields_populated"
                break
            if total_cost + cost > cost_budget:
                stopped_reason = "cost_budget_reached"
                break

            total_cost += cost
            nodes_expanded += 1
            expanded_order.append({"step": step_name, "cost": cost})

            if step_name == "order_payment_db":
                order_rec = (self.db_store.get_order(order_id) if self.db_store else self.mock_db.get("orders", {}).get(order_id)) if order_id else None
                pay_rec = (self.db_store.get_payment(order_id) if self.db_store else self.mock_db.get("payments", {}).get(order_id)) if order_id else None
                if order_rec:
                    nid = f"ORD_{order_id}"
                    evidence_graph.register_authoritative_record(nid, "OrderRecord", order_rec, req_id)
                    retrieved_ids.append(nid)
                    self._merge_db_fields(case_state, order_rec, "db")
                    case_state.order_exists = True
                    case_state.order_customer_id = order_rec.get("customer_id")
                    case_state.field_sources["order_exists"] = "db"
                    case_state.field_sources["order_customer_id"] = "db"
                elif order_id:
                    case_state.order_exists = False
                    case_state.field_sources["order_exists"] = "db"

                if pay_rec:
                    pid_node = pay_rec.get("payment_id", f"PAY_{order_id}")
                    evidence_graph.register_authoritative_record(pid_node, "PaymentRecord", pay_rec, req_id)
                    retrieved_ids.append(pid_node)
                    case_state.payment_record = pay_rec
                    case_state.field_sources["payment_record"] = "db"

            elif step_name == "claims_and_tickets":
                cust_rec = (self.db_store.get_customer(customer_id) or {}) if (self.db_store and customer_id) else self.mock_db.get("customers", {}).get(customer_id, {})
                if cust_rec:
                    cid_node = f"CUST_REC_{customer_id}"
                    evidence_graph.register_authoritative_record(cid_node, "PriorDecision", cust_rec, req_id)
                    retrieved_ids.append(cid_node)
                    self._merge_db_fields(case_state, cust_rec, "db")

                prev_decisions = (self.db_store.get_prior_decisions(customer_id) if self.db_store else self.mock_db.get("prior_decisions", {}).get(customer_id, [])) if customer_id else []
                for pd in prev_decisions:
                    pd_id = pd.get("decision_id", f"DEC_{customer_id}")
                    evidence_graph.register_authoritative_record(pd_id, "PriorDecision", pd, req_id)
                    retrieved_ids.append(pd_id)

                prev_claims = (self.db_store.get_previous_claims(order_id) if self.db_store else self.mock_db.get("previous_claims", {}).get(order_id, [])) if order_id else []
                for clm in prev_claims:
                    clm_id = clm.get("claim_id", f"CLM_{order_id}")
                    evidence_graph.register_authoritative_record(clm_id, "PreviousClaim", clm, req_id)
                    retrieved_ids.append(clm_id)
                    if clm.get("status") == "open_duplicate":
                        case_state.duplicate_claim_detected = True
                        case_state.previous_refund_check_status = "duplicate_found"
                if not prev_claims and case_state.previous_refund_check_status in {None, "clear"}:
                    case_state.previous_refund_check_status = "completed"
                    case_state.duplicate_claim_detected = False

            elif step_name == "fulfillment_logs":
                ful_rec = (self.db_store.get_fulfillment_log(order_id) if self.db_store else self.mock_db.get("fulfillment_logs", {}).get(order_id)) if order_id else None
                if ful_rec:
                    fid = f"FUL_{order_id}"
                    evidence_graph.register_authoritative_record(fid, "FulfillmentLog", ful_rec, req_id)
                    retrieved_ids.append(fid)
                    self._merge_db_fields(case_state, ful_rec, "db")

            elif step_name == "external_verification":
                ext_rec = (self.db_store.get_external_verification(order_id) if self.db_store else self.mock_db.get("external_verifications", {}).get(order_id)) if order_id else None
                if ext_rec:
                    eid = f"EXT_{order_id}"
                    evidence_graph.register_authoritative_record(eid, "ExternalVerification", ext_rec, req_id)
                    retrieved_ids.append(eid)
                    self._merge_db_fields(case_state, ext_rec, "external_verification")

        trace = SearchTrace(
            nodes_expanded=nodes_expanded,
            total_cost=total_cost,
            retrieved_evidence_ids=retrieved_ids,
            expanded_order=expanded_order,
            stopped_reason=stopped_reason,
        )
        return case_state, trace

    @staticmethod
    def _merge_db_fields(case_state: CaseState, record: Dict[str, Any], source_tag: str) -> None:
        for k, v in record.items():
            if v is not None:
                case_state.authoritative_facts[k] = v
            if hasattr(case_state, k) and v is not None:
                # Authoritative DB overwrites provisional user claims for ground-truth fields
                setattr(case_state, k, v)
                case_state.field_sources[k] = source_tag

    # ------------------------------------------------------------------
    # 3. DFS Conflict Path Search on G_E
    # ------------------------------------------------------------------
    def dfs_conflict_paths(self, evidence_graph: DynamicEvidenceGraph) -> List[ConflictPath]:
        """
        Traverse TEMPORALLY_FOLLOWS and CONTRADICTS edges using DFS from the
        earliest TurnStatement / authoritative nodes to collect all conflict paths.
        """
        conflicts: List[ConflictPath] = []
        seen_keys: Set[Tuple[str, str, str]] = set()
        visited_nodes: Set[str] = set()

        def _dfs(node_id: str) -> None:
            if node_id in visited_nodes:
                return
            visited_nodes.add(node_id)
            for edge in evidence_graph.out_adj.get(node_id, []):
                if edge.edge_type == "CONTRADICTS":
                    field_name = str(edge.attributes.get("field", "unknown"))
                    key = (edge.source, edge.target, field_name)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        conflicts.append(ConflictPath(
                            field=field_name,
                            user_claim=edge.attributes.get("user_claim"),
                            authoritative_value=edge.attributes.get("authoritative_value"),
                            edge_type="CONTRADICTS",
                            source_node_id=edge.source,
                            target_node_id=edge.target,
                            details=str(edge.attributes.get("kind", "user_vs_authoritative")),
                        ))
                if edge.edge_type in {"TEMPORALLY_FOLLOWS", "CONTRADICTS", "REFERS_TO"}:
                    _dfs(edge.target)

        for nid in list(evidence_graph.nodes.keys()):
            if nid not in visited_nodes:
                _dfs(nid)

        return conflicts
