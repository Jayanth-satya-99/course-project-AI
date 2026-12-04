"""
Thread-scoped InMemorySaver checkpointer for multi-turn conversation state.
Persists full SessionState (transcript, CaseState, NLU history, belief_history,
executed checks, and prior plans) keyed by configurable thread_id.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class InMemorySaver:
    """In-memory thread checkpoint saver matching LangGraph's checkpointer interface."""

    def __init__(self) -> None:
        self._storage: Dict[str, List[Dict[str, Any]]] = {}

    @staticmethod
    def _thread_id(config: Dict[str, Any]) -> str:
        return str((config or {}).get("configurable", {}).get("thread_id", "default_web_session"))

    def put(
        self,
        config: Dict[str, Any],
        checkpoint: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tid = self._thread_id(config)
        entry = {
            "thread_id": tid,
            "checkpoint": checkpoint,
            "metadata": dict(metadata or {}),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        self._storage.setdefault(tid, []).append(entry)
        return entry

    def get(self, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        tid = self._thread_id(config)
        history = self._storage.get(tid)
        if not history:
            return None
        return history[-1]["checkpoint"]

    def get_tuple(self, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        tid = self._thread_id(config)
        history = self._storage.get(tid)
        if not history:
            return None
        return history[-1]

    def list(self, config: Dict[str, Any]) -> List[Dict[str, Any]]:
        tid = self._thread_id(config)
        return list(self._storage.get(tid, []))

    def delete_thread(self, thread_id: str) -> None:
        self._storage.pop(str(thread_id), None)
