# Module 5 package
from .agents import (
    CooperativeCustomerAgent,
    CustomerServiceAgent,
    FraudAnalysisAgent,
    HumanManagerAgent,
    PolicyVerificationAgent,
    RedTeamAgent,
)
from .evaluate_system import run_evaluation
from .llm_client import BaseLLMClient, DeterministicMockLLMClient, OpenAICompatibleLLMClient
from .naive_baseline import NaiveLLMAgent
from .response_audit_guard import ResponseAuditGuard
from .simulation_env import PolicyAdherentMultiAgentSystem

try:
    from .generator import ResponseGenerator
    from .multi_agent_sim import MultiAgentEnvironment
except ImportError:  # pragma: no cover - optional legacy imports
    ResponseGenerator = None  # type: ignore
    MultiAgentEnvironment = None  # type: ignore
