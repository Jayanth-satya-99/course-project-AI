"""
Module 3 — Discrete Bayesian Network (FraudBayesianNetwork).
Models all 7 required factors + TransactionHistoryRisk + CaseUnusualness safeguard.
Uses pgmpy >= 1.0 (DiscreteBayesianNetwork + VariableElimination) when installed,
with an exact pure-Python enumeration inference fallback so it runs everywhere.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, List, Optional, Tuple

try:
    from pgmpy.factors.discrete import TabularCPD  # type: ignore
    from pgmpy.inference import VariableElimination  # type: ignore
    from pgmpy.models import DiscreteBayesianNetwork  # type: ignore
    HAS_PGMPY = True
except ImportError:
    HAS_PGMPY = False


class FraudBayesianNetwork:
    """
    11-node Discrete Bayesian Network for Fraud & GenuineEligibility inference.

    DAG Structure:
      TransactionHistoryRisk -> Fraud
      Fraud, CaseUnusualness -> GenuineEligibility
      Fraud -> StatementConsistency
      Fraud, CaseUnusualness -> DocumentAuthenticity
      Fraud -> TimestampConsistency
      Fraud -> FraudCaseSimilarity
      Fraud, ExternalSourceReliability -> ExternalVerificationOutcome
      Fraud, CaseUnusualness -> InformationCompleteness

    Fairness Safeguard:
      CaseUnusualness has NO edge into Fraud, so unusual-but-genuine claims
      with partial/weak initial evidence explain away missingness without spiking P(Fraud).
    """

    STATES: Dict[str, List[str]] = {
        "TransactionHistoryRisk": ["clean", "moderate", "high"],
        "CaseUnusualness": ["common", "unusual"],
        "Fraud": ["false", "true"],
        "GenuineEligibility": ["ineligible", "eligible"],
        "StatementConsistency": ["consistent", "minor_gap", "contradictory"],
        "DocumentAuthenticity": ["authentic", "weak_or_blurry", "tampered_fabricated", "missing"],
        "TimestampConsistency": ["matched", "minor_drift", "contradictory"],
        "FraudCaseSimilarity": ["low", "medium", "high"],
        "ExternalSourceReliability": ["high", "medium", "low"],
        "ExternalVerificationOutcome": ["supports_claim", "inconclusive", "refutes_claim", "unchecked"],
        "InformationCompleteness": ["complete", "partial_missing", "severely_missing"],
    }

    EDGES: List[Tuple[str, str]] = [
        ("TransactionHistoryRisk", "Fraud"),
        ("Fraud", "GenuineEligibility"),
        ("CaseUnusualness", "GenuineEligibility"),
        ("Fraud", "StatementConsistency"),
        ("Fraud", "DocumentAuthenticity"),
        ("CaseUnusualness", "DocumentAuthenticity"),
        ("Fraud", "TimestampConsistency"),
        ("Fraud", "FraudCaseSimilarity"),
        ("Fraud", "ExternalVerificationOutcome"),
        ("ExternalSourceReliability", "ExternalVerificationOutcome"),
        ("Fraud", "InformationCompleteness"),
        ("CaseUnusualness", "InformationCompleteness"),
    ]

    PARENTS: Dict[str, List[str]] = {
        "TransactionHistoryRisk": [],
        "CaseUnusualness": [],
        "Fraud": ["TransactionHistoryRisk"],
        "GenuineEligibility": ["Fraud", "CaseUnusualness"],
        "StatementConsistency": ["Fraud"],
        "DocumentAuthenticity": ["Fraud", "CaseUnusualness"],
        "TimestampConsistency": ["Fraud"],
        "FraudCaseSimilarity": ["Fraud"],
        "ExternalSourceReliability": [],
        "ExternalVerificationOutcome": ["Fraud", "ExternalSourceReliability"],
        "InformationCompleteness": ["Fraud", "CaseUnusualness"],
    }

    def __init__(self):
        self.cpds = self._build_cpds()
        self.pgmpy_model = None
        self.pgmpy_infer = None
        if HAS_PGMPY:
            self._init_pgmpy()
        self.check_model()

    def _build_cpds(self) -> Dict[str, Dict[Tuple[str, ...], List[float]]]:
        """
        Return normalized probability tables keyed by node -> {parent_state_tuple: [probs]}.
        """
        return {
            "TransactionHistoryRisk": {
                (): [0.75, 0.18, 0.07],  # clean, moderate, high
            },
            "CaseUnusualness": {
                (): [0.85, 0.15],  # common, unusual
            },
            "ExternalSourceReliability": {
                (): [0.60, 0.25, 0.15],  # high, medium, low
            },
            "Fraud": {
                ("clean",): [0.92, 0.08],
                ("moderate",): [0.72, 0.28],
                ("high",): [0.35, 0.65],
            },
            "GenuineEligibility": {
                # (Fraud, CaseUnusualness) -> [ineligible, eligible]
                ("false", "common"): [0.06, 0.94],
                ("false", "unusual"): [0.10, 0.90],
                ("true", "common"): [0.97, 0.03],
                ("true", "unusual"): [0.96, 0.04],
            },
            "StatementConsistency": {
                # (Fraud,) -> [consistent, minor_gap, contradictory]
                ("false",): [0.85, 0.12, 0.03],
                ("true",): [0.15, 0.30, 0.55],
            },
            "DocumentAuthenticity": {
                # (Fraud, CaseUnusualness) -> [authentic, weak_or_blurry, tampered_fabricated, missing]
                ("false", "common"): [0.68, 0.12, 0.01, 0.19],
                ("false", "unusual"): [0.40, 0.28, 0.01, 0.31],
                ("true", "common"): [0.08, 0.17, 0.55, 0.20],
                ("true", "unusual"): [0.08, 0.17, 0.55, 0.20],
            },
            "TimestampConsistency": {
                # (Fraud,) -> [matched, minor_drift, contradictory]
                ("false",): [0.88, 0.10, 0.02],
                ("true",): [0.20, 0.25, 0.55],
            },
            "FraudCaseSimilarity": {
                # (Fraud,) -> [low, medium, high]
                ("false",): [0.85, 0.12, 0.03],
                ("true",): [0.12, 0.33, 0.55],
            },
            "ExternalVerificationOutcome": {
                # (Fraud, ExternalSourceReliability) -> [supports_claim, inconclusive, refutes_claim, unchecked]
                ("false", "high"): [0.78, 0.07, 0.02, 0.13],
                ("false", "medium"): [0.65, 0.15, 0.07, 0.13],
                ("false", "low"): [0.45, 0.25, 0.17, 0.13],
                ("true", "high"): [0.03, 0.12, 0.72, 0.13],
                ("true", "medium"): [0.10, 0.22, 0.55, 0.13],
                ("true", "low"): [0.22, 0.30, 0.35, 0.13],
            },
            "InformationCompleteness": {
                # (Fraud, CaseUnusualness) -> [complete, partial_missing, severely_missing]
                ("false", "common"): [0.72, 0.23, 0.05],
                ("false", "unusual"): [0.45, 0.45, 0.10],
                ("true", "common"): [0.25, 0.40, 0.35],
                ("true", "unusual"): [0.25, 0.40, 0.35],
            },
        }

    def _init_pgmpy(self) -> None:
        model = DiscreteBayesianNetwork(self.EDGES)
        tabular_cpds = []
        for node, parents in self.PARENTS.items():
            table = self.cpds[node]
            states_cnt = len(self.STATES[node])
            if not parents:
                probs = table[()]
                values = [[p] for p in probs]
                tabular_cpds.append(
                    TabularCPD(
                        variable=node,
                        variable_card=states_cnt,
                        values=values,
                        state_names={node: self.STATES[node]},
                    )
                )
            else:
                parent_combos = list(product(*(self.STATES[p] for p in parents)))
                values = [
                    [table[combo][row_idx] for combo in parent_combos]
                    for row_idx in range(states_cnt)
                ]
                state_names = {node: self.STATES[node]}
                for p in parents:
                    state_names[p] = self.STATES[p]
                tabular_cpds.append(
                    TabularCPD(
                        variable=node,
                        variable_card=states_cnt,
                        values=values,
                        evidence=parents,
                        evidence_card=[len(self.STATES[p]) for p in parents],
                        state_names=state_names,
                    )
                )
        model.add_cpds(*tabular_cpds)
        model.check_model()
        self.pgmpy_model = model
        self.pgmpy_infer = VariableElimination(model)

    def check_model(self) -> bool:
        """Validate all CPDs are normalized to 1.0 and parent-child DAG is acyclic."""
        if self.pgmpy_model is not None:
            self.pgmpy_model.check_model()
        for node, table in self.cpds.items():
            for combo, probs in table.items():
                if len(probs) != len(self.STATES[node]):
                    raise ValueError(f"CPD length mismatch at {node}{combo}")
                if abs(sum(probs) - 1.0) > 1e-6:
                    raise ValueError(f"CPD does not sum to 1 at {node}{combo}: {sum(probs)}")
        return True

    def _exact_query_pure(self, target: str, evidence: Dict[str, str]) -> Dict[str, float]:
        """Exact joint enumeration fallback over the 11-node BN."""
        nodes = list(self.STATES.keys())
        unobserved = [n for n in nodes if n not in evidence]
        totals = {s: 0.0 for s in self.STATES[target]}

        if target in evidence:
            for s in totals:
                totals[s] = 1.0 if s == evidence[target] else 0.0
            return totals

        domains = [self.STATES[n] for n in unobserved]
        for assignment_vals in product(*domains):
            assign = dict(evidence)
            for n, v in zip(unobserved, assignment_vals):
                assign[n] = v
            prob = 1.0
            for n in nodes:
                parents = self.PARENTS[n]
                p_tuple = tuple(assign[p] for p in parents)
                idx = self.STATES[n].index(assign[n])
                prob *= self.cpds[n][p_tuple][idx]
                if prob == 0.0:
                    break
            totals[assign[target]] += prob

        z = sum(totals.values())
        if z > 0:
            for s in totals:
                totals[s] /= z
        return totals

    def _query(self, target: str, evidence: Dict[str, str]) -> Dict[str, float]:
        if self.pgmpy_infer is not None:
            res = self.pgmpy_infer.query(variables=[target], evidence=evidence, show_progress=False)
            return {
                state: float(res.values[idx])
                for idx, state in enumerate(self.STATES[target])
            }
        return self._exact_query_pure(target, evidence)

    def infer(self, evidence: Dict[str, str]) -> Dict[str, Any]:
        """Run exact inference for Fraud and GenuineEligibility + leave-one-out drivers."""
        clean_ev = {
            k: v for k, v in evidence.items()
            if k in self.STATES and v in self.STATES[k]
        }
        fraud_dist = self._query("Fraud", clean_ev)
        elig_dist = self._query("GenuineEligibility", clean_ev)
        fraud_prob = round(fraud_dist["true"], 4)
        elig_prob = round(elig_dist["eligible"], 4)

        # Leave-one-out sensitivity for interpretable top drivers
        driver_deltas: List[Tuple[float, str, str]] = []
        for k, v in clean_ev.items():
            if k in {"Fraud", "GenuineEligibility"}:
                continue
            reduced = {ek: ev for ek, ev in clean_ev.items() if ek != k}
            wo_prob = self._query("Fraud", reduced)["true"]
            delta = fraud_prob - wo_prob
            driver_deltas.append((abs(delta), f"{k}={v} ({delta:+.3f})", k))

        driver_deltas.sort(reverse=True)
        top_drivers = [label for _, label, _ in driver_deltas[:4]]

        return {
            "fraud_probability": fraud_prob,
            "eligibility_probability": elig_prob,
            "top_drivers": top_drivers,
            "evidence_used": clean_ev,
        }

    def export_dag_summary(self) -> Dict[str, Any]:
        return {
            "nodes": list(self.STATES.keys()),
            "edges": [{"source": u, "target": v} for u, v in self.EDGES],
            "states": dict(self.STATES),
            "backend": "pgmpy" if HAS_PGMPY else "pure_python_exact",
        }
