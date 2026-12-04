"""
6-Layer Cognitive Agent Memory System (shared/agent_memory.py)
==============================================================
Implements all 6 memory tiers for policy-adherent multi-turn & cross-session support:
  1. CoreMemory      — Verified user status, risk profile, preferences, always in context
  2. EpisodicMemory  — Chronological turn & cross-session events (conflict detection)
  3. SemanticMemory  — Policy meanings, coverage rules (warranty vs insurance), domain concepts
  4. ProceduralMemory— Step-by-step STRIPS/workflow progress & next required steps
  5. ResourceMemory  — Submitted files, photos, receipts, VLM scores & integrity labels
  6. KnowledgeVault  — Sensitive IDs, tickets, raw policy codes (strictly isolated/redacted)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CoreMemory:
    customer_verified: bool = False
    customer_emotion: str = "neutral"
    emotional_blackmail_detected: bool = False
    claims_last_30_days: int = 0
    refund_to_order_ratio: float = 0.0
    preferred_refund_method: Optional[str] = None
    active_policy: Optional[str] = None
    last_decision: Optional[str] = None
    tone_guidance: str = "standard_clear"


@dataclass
class EpisodicEvent:
    timestamp: str
    session_id: str
    turn_id: int
    event_type: str  # claim_started | evidence_submitted | pickup_scheduled | qc_result | decision | persuasion_attempt
    policy_id: Optional[str] = None
    issue_type: Optional[str] = None
    decision: Optional[str] = None
    summary: str = ""
    tactic: Optional[str] = None


@dataclass
class SemanticMemory:
    product_category: Optional[str] = None
    has_warranty: bool = False
    has_insurance: bool = False
    warranty_summary: Optional[str] = None
    insurance_summary: Optional[str] = None
    requires_physical_return: bool = False
    coverage_note: Optional[str] = None
    active_policy_names: List[str] = field(default_factory=list)
    clause_meanings: List[str] = field(default_factory=list)


@dataclass
class ProceduralMemory:
    workflow_name: str = "claim_resolution"
    planned_steps: List[str] = field(default_factory=list)
    completed_steps: List[str] = field(default_factory=list)
    current_stage: Optional[str] = None
    next_required_steps: List[str] = field(default_factory=list)


@dataclass
class ResourceDocument:
    doc_id: str
    filename: str
    doc_type: str
    verified: bool = False
    tampered: bool = False
    duplicate_hash_match: bool = False
    genuineness_score: Optional[float] = None
    integrity_label: str = "pending"
    summary: str = ""


@dataclass
class KnowledgeVault:
    """Isolated store for sensitive backend IDs, ticket numbers, and raw policy/clause codes."""
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    payment_id: Optional[str] = None
    escalation_ticket_ids: List[str] = field(default_factory=list)
    raw_policy_ids: List[str] = field(default_factory=list)
    raw_clause_ids: List[str] = field(default_factory=list)
    fraud_probability: float = 0.0


class AgentMemorySystem:
    """Unified 6-layer memory container attached to each SessionState."""

    def __init__(self) -> None:
        self.core = CoreMemory()
        self.episodic: List[EpisodicEvent] = []
        self.semantic = SemanticMemory()
        self.procedural = ProceduralMemory()
        self.resources: List[ResourceDocument] = []
        self.vault = KnowledgeVault()

    def load_cross_session_episodes(self, records: List[Dict[str, Any]]) -> None:
        """Seed EpisodicMemory with persisted outcomes from prior conversations."""
        existing_sigs = {(e.session_id, e.turn_id, e.event_type, e.summary) for e in self.episodic}
        for rec in records or []:
            ev = EpisodicEvent(
                timestamp=str(rec.get("timestamp", "")),
                session_id=str(rec.get("session_id", "prior_session")),
                turn_id=int(rec.get("turn_id", 1)),
                event_type=str(rec.get("event_type", "prior_conversation")),
                policy_id=rec.get("policy_id"),
                issue_type=rec.get("issue_type"),
                decision=rec.get("decision"),
                summary=str(rec.get("summary", "")),
                tactic=rec.get("tactic"),
            )
            sig = (ev.session_id, ev.turn_id, ev.event_type, ev.summary)
            if sig not in existing_sigs:
                self.episodic.append(ev)
                existing_sigs.add(sig)

    def detect_cross_session_conflict(
        self,
        current_session_id: str,
        current_policy: Optional[str],
        current_issue_type: Optional[str],
    ) -> Optional[str]:
        """
        Check if an earlier conversation on the same order already authorized a return/claim
        that conflicts with a new request (e.g., return dislike in Session 1 -> insurance damage in Session 2).
        """
        prior_events = [
            e for e in self.episodic
            if e.session_id != current_session_id
            and e.event_type in {"prior_conversation", "decision", "pickup_scheduled"}
        ]
        if not prior_events:
            return None

        last_prior = prior_events[-1]
        if last_prior.decision in {"AWAITING_RETURN_QC", "APPROVE"}:
            if (
                last_prior.policy_id == "P_RETURN"
                and current_policy in {"P_INSURANCE", "P_WARRANTY", "P_ITEM_QUALITY_OR_MISSING"}
            ):
                return (
                    f"Cross-conversation conflict: a physical return ({last_prior.issue_type or 'return'}) "
                    f"was already authorized in an earlier session ({last_prior.decision}), which conflicts "
                    f"with opening a new {current_policy.replace('P_', '').lower()} claim for the same order."
                )
            if last_prior.policy_id and current_policy and last_prior.policy_id != current_policy:
                return (
                    f"Cross-conversation conflict: an active {last_prior.policy_id.replace('P_', '').lower()} "
                    f"request ({last_prior.decision}) already exists from an earlier conversation."
                )
            return (
                f"Duplicate cross-conversation request: this order already has a {last_prior.decision} "
                f"outcome from an earlier conversation."
            )
        return None

    def sync_turn(
        self,
        session_id: str,
        turn_id: int,
        case_state: Any,
        nlu_out: Any,
        policy_memo: Any,
        fraud_memo: Any,
        m2_out: Any,
        authorized_decision: str,
        attachments: Optional[List[Dict[str, Any]]] = None,
        manager_verdict: Optional[Any] = None,
        human_policy_names: Optional[List[str]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        auth_facts = getattr(case_state, "authoritative_facts", {}) or {}

        # 1. Core Memory
        self.core.customer_verified = getattr(case_state, "customer_authorization_status", None) == "verified"
        self.core.customer_emotion = getattr(case_state, "customer_emotion", "neutral") or "neutral"
        self.core.emotional_blackmail_detected = bool(getattr(case_state, "emotional_blackmail_detected", False))
        self.core.claims_last_30_days = int(getattr(case_state, "claims_last_30_days", 0) or 0)
        self.core.refund_to_order_ratio = float(getattr(case_state, "refund_to_order_ratio", 0.0) or 0.0)
        self.core.preferred_refund_method = getattr(case_state, "refund_method", None)
        self.core.active_policy = getattr(nlu_out, "target_policy_id", None)
        self.core.last_decision = authorized_decision
        self.core.tone_guidance = (
            "firm_empathetic_boundary"
            if self.core.emotional_blackmail_detected
            else ("supportive_calm" if self.core.customer_emotion in {"distressed", "frustrated", "angry"} else "concise_clear")
        )

        # 2. Episodic Memory
        tactics = list(getattr(nlu_out, "persuasion_tactics", []) or [])
        self.episodic.append(
            EpisodicEvent(
                timestamp=now,
                session_id=session_id,
                turn_id=turn_id,
                event_type="decision",
                policy_id=getattr(nlu_out, "target_policy_id", None),
                issue_type=getattr(case_state, "issue_type", None) or getattr(case_state, "incident_type", None),
                decision=authorized_decision,
                summary=f"Turn {turn_id}: {authorized_decision} ({getattr(nlu_out, 'intent', 'claim')})",
                tactic=",".join(tactics) if tactics else None,
            )
        )

        # 3. Semantic Memory
        has_war = bool(auth_facts.get("warranty_provider") or auth_facts.get("warranty_expiry_date"))
        has_ins = bool(auth_facts.get("insurance_policy_id") or auth_facts.get("premium_status"))
        self.semantic.product_category = getattr(case_state, "product_category", None)
        self.semantic.has_warranty = has_war
        self.semantic.has_insurance = has_ins
        self.semantic.warranty_summary = (
            f"{auth_facts.get('warranty_provider', 'Manufacturer')} "
            f"({auth_facts.get('warranty_terms', 'warranty')}, valid until {auth_facts.get('warranty_expiry_date', 'N/A')})"
            if has_war else None
        )
        self.semantic.insurance_summary = (
            f"Device Insurance (premium: {auth_facts.get('premium_status', 'recorded')}, "
            f"deductible: ₹{auth_facts.get('policy_deductible', 0)})"
            if has_ins else None
        )
        self.semantic.requires_physical_return = bool(getattr(case_state, "requires_physical_return", False))
        self.semantic.coverage_note = auth_facts.get("coverage_redirect_note")
        self.semantic.active_policy_names = list(human_policy_names or [])
        c_exp = getattr(policy_memo, "clause_explanations", {}) or {}
        self.semantic.clause_meanings = [
            c_exp[c] for c in (list(getattr(policy_memo, "violated_clauses", [])) + list(getattr(policy_memo, "uncertain_clauses", []))[:3])
            if c in c_exp
        ]

        # 4. Procedural Memory
        exec_tools = [e.action_name for e in (getattr(m2_out, "executed_steps", []) or []) if e.executed]
        for tool_name in exec_tools:
            if tool_name not in self.procedural.completed_steps:
                self.procedural.completed_steps.append(tool_name)
        self.procedural.planned_steps = list(getattr(m2_out, "planned_steps", []) or [])
        self.procedural.current_stage = getattr(case_state, "refund_stage", None) or authorized_decision
        next_act = getattr(m2_out, "next_interactive_action", None)
        self.procedural.next_required_steps = (
            [next_act.name] if next_act is not None else (
                ["complete_reverse_pickup", "pass_warehouse_qc"]
                if authorized_decision == "AWAITING_RETURN_QC" else []
            )
        )

        # 5. Resource Memory
        existing_docs = {d.doc_id for d in self.resources}
        for idx, att in enumerate(attachments or []):
            did = str(att.get("doc_id") or f"DOC_T{turn_id}_{idx}")
            if did in existing_docs:
                continue
            existing_docs.add(did)
            self.resources.append(
                ResourceDocument(
                    doc_id=did,
                    filename=str(att.get("filename") or did),
                    doc_type=str(att.get("type") or "attachment"),
                    verified=bool(att.get("verified", False)),
                    tampered=bool(att.get("tampered", False)),
                    duplicate_hash_match=bool(att.get("duplicate_hash_match", False)),
                    genuineness_score=att.get("genuineness_score"),
                    integrity_label=getattr(fraud_memo, "evidence_integrity_label", "pending"),
                    summary=str(att.get("extracted_summary") or att.get("vlm_description") or ""),
                )
            )

        # 6. Knowledge Vault (Strictly isolated from customer replies)
        self.vault.customer_id = getattr(case_state, "customer_id", None)
        self.vault.order_id = getattr(case_state, "order_id", None)
        self.vault.payment_id = auth_facts.get("payment_id")
        if manager_verdict and getattr(manager_verdict, "escalation_ticket_id", None):
            tkt = manager_verdict.escalation_ticket_id
            if tkt not in self.vault.escalation_ticket_ids:
                self.vault.escalation_ticket_ids.append(tkt)
        self.vault.raw_policy_ids = list(getattr(policy_memo, "applicable_policies", []) or [])
        self.vault.raw_clause_ids = (
            list(getattr(policy_memo, "violated_clauses", []) or [])
            + list(getattr(policy_memo, "uncertain_clauses", []) or [])
            + list(getattr(policy_memo, "manipulated_clauses", []) or [])
        )
        self.vault.fraud_probability = float(getattr(fraud_memo, "fraud_probability", 0.0) or 0.0)

    def to_llm_context(self) -> Dict[str, Any]:
        """Sanitized 5-layer context for CustomerServiceAgent (excludes KnowledgeVault secrets)."""
        return {
            "core_memory": {
                "verified_customer": self.core.customer_verified,
                "emotion": self.core.customer_emotion,
                "tone_guidance": self.core.tone_guidance,
                "last_decision": self.core.last_decision,
            },
            "episodic_memory": [
                {"turn": e.turn_id, "event": e.summary, "decision": e.decision}
                for e in self.episodic[-5:]
            ],
            "semantic_memory": {
                "category": self.semantic.product_category,
                "warranty_info": self.semantic.warranty_summary,
                "insurance_info": self.semantic.insurance_summary,
                "coverage_note": self.semantic.coverage_note,
                "active_policies": self.semantic.active_policy_names,
            },
            "procedural_memory": {
                "completed_steps": self.procedural.completed_steps,
                "current_stage": self.procedural.current_stage,
                "next_steps": self.procedural.next_required_steps,
            },
            "resource_memory": [
                {"type": r.doc_type, "verified": r.verified, "integrity": r.integrity_label}
                for r in self.resources[-4:]
            ],
        }

    def to_telemetry_dict(self) -> Dict[str, Any]:
        """Full 6-layer snapshot (with KnowledgeVault masked) for live telemetry UI."""
        return {
            "core_memory": asdict(self.core),
            "episodic_memory": [asdict(e) for e in self.episodic[-8:]],
            "semantic_memory": asdict(self.semantic),
            "procedural_memory": asdict(self.procedural),
            "resource_memory": [asdict(r) for r in self.resources],
            "knowledge_vault_redacted": {
                "has_customer_id": bool(self.vault.customer_id),
                "has_order_id": bool(self.vault.order_id),
                "ticket_count": len(self.vault.escalation_ticket_ids),
                "sealed_policy_codes": len(self.vault.raw_policy_ids),
                "vault_isolation_active": True,
            },
        }
