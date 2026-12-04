# Module 3 package
from .bayesian_model import FraudBayesianNetwork
from .module3_pipeline import Module3Engine

try:
    from .bayesian import BayesianRiskAssessor
except ImportError:  # pragma: no cover - optional numpy dependency in legacy module
    BayesianRiskAssessor = None  # type: ignore
