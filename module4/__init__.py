# Module 4 package
from .nlu_extractor import NLUExtractor as HybridNLUExtractor
from .schemas import BenchmarkMetrics, OfflineTransition, RLAction, RLDecision

try:
    from .nlu import NLUExtractor
    from .rl_agent import RLAgent
except ImportError:  # pragma: no cover - optional numpy dependency in legacy module
    NLUExtractor = HybridNLUExtractor  # type: ignore
    RLAgent = None  # type: ignore
