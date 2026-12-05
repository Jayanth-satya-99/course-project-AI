# Module 5 package
from .agents import (
    CooperativeCustomerAgent,
    CustomerServiceAgent,
    FraudAnalysisAgent,
    HumanManagerAgent,
    PolicyVerificationAgent,
    RedTeamAgent,
)
from .llm_client import BaseLLMClient, DeterministicMockLLMClient, OpenAICompatibleLLMClient
from .naive_baseline import NaiveLLMAgent
from .response_audit_guard import ResponseAuditGuard
from .simulation_env import PolicyAdherentMultiAgentSystem


def __getattr__(name: str):
    if name == "run_evaluation":
        from .evaluate_system import run_evaluation
        return run_evaluation
    raise AttributeError(name)
