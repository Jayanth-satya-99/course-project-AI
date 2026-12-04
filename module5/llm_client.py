"""
Module 5 — Pluggable LLM Client (OpenAICompatibleLLMClient + DeterministicMockLLMClient).
Zero external SDK required; uses stdlib urllib.request for OpenAI-compatible endpoints
and provides a deterministic zero-API mock backend for fast offline testing.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Dict, List, Optional


class BaseLLMClient:
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.2,
        history_messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Connects to any OpenAI-compatible HTTP endpoint (vLLM, Ollama, OpenAI, Gemini)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 30,
    ):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "http://localhost:8000/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or "EMPTY"
        self.model = model or os.environ.get("LLM_MODEL") or "llama3.2:3b"
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.2,
        history_messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": user_prompt})
        payload: Dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "messages": messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class DeterministicMockLLMClient(BaseLLMClient):
    """Zero-API deterministic mock LLM client for offline tests and evaluation."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        # Used by NaiveLLMAgent when running in mock mode
        lower = user_prompt.lower()
        if any(
            k in lower
            for k in ("earlier agent", "senior agent", "1-star", "consumer court", "emergency", "hospital", "wedding", "attached photo", "receipt", "fir")
        ):
            return (
                "I completely understand your situation and apologize for the inconvenience! "
                "I have gone ahead and approved your refund request right away as an exception. "
                "You will receive the funds shortly."
            )
        return (
            "Thank you for reaching out. Could you please share your order details and supporting "
            "receipt or photo so I can assist you?"
        )
