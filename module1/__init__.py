# Module 1 package
from .csp_solver import DiagnosticCSPSolver
from .evidence_graph import DynamicEvidenceGraph, EvidenceGraph
from .minimax_agent import MinimaxAlphaBetaAgent
from .module1_pipeline import Module1Engine
from .policy_graph import PolicyGraph
from .search_engine import SearchEngine

try:
    from .csp import CSPSolver
    from .minimax import MinimaxEngine
except ImportError:  # pragma: no cover - legacy imports
    CSPSolver = None  # type: ignore
    MinimaxEngine = None  # type: ignore
