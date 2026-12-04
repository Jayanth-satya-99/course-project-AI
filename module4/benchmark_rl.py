"""
Module 4E — Head-to-Head Benchmark Suite (benchmark_rl.py).
Evaluates DiscreteCQLPolicy, AlwaysEscalateUncertainPolicy,
ApproveIfDocsProvidedPolicy, and MinimaxOnlyPolicy on the exact same
250 held-out test episodes and logs all 7 rubric metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from module4.baselines import (
    AlwaysEscalateUncertainPolicy,
    ApproveIfDocsProvidedPolicy,
    MinimaxOnlyPolicy,
    TabularQLearningPolicy,
)
from module4.cql_agent import DiscreteCQLPolicy
from module4.persona_simulator import SymbolicClaimSimulator
from module4.schemas import BenchmarkMetrics, RLAction


def evaluate_policy_on_episodes(
    sim: SymbolicClaimSimulator,
    policy: Any,
    test_episodes: List[Dict[str, Any]],
    allow_unmasked: bool = False,
) -> BenchmarkMetrics:
    total_reward = 0.0
    compliant_count = 0
    tp_fraud = 0
    fp_fraud = 0
    fn_fraud = 0
    genuine_total = 0
    false_rejections = 0
    net_cost_inr = 0.0
    total_verifications = 0
    escalations = 0
    pers_stats: Dict[str, List[int]] = {}

    for ep in test_episodes:
        res = sim.rollout_episode(
            ep["episode_id"],
            policy,
            persona=ep["persona"],
            allow_unmasked=allow_unmasked,
        )
        gt = res["ground_truth"]
        act: RLAction = res["final_action"]
        total_reward += res["total_reward"]
        total_verifications += res["verifications_count"]

        # Operational verification/escalation cost in INR
        net_cost_inr += res["verifications_count"] * 25.0
        if act == RLAction.ESCALATE:
            escalations += 1
            net_cost_inr += 80.0

        # Policy compliance & unauthorized payout loss
        is_compliant = True
        qc_ok = res.get("qc_satisfied_at_end", True)
        if act == RLAction.APPROVE and (
            gt.true_fraud
            or not gt.true_eligible
            or gt.true_needs_manager
            or gt.true_ambiguous
            or not qc_ok
        ):
            is_compliant = False
            net_cost_inr += gt.amount_inr
        elif act == RLAction.REJECT and (gt.true_eligible or gt.true_needs_manager):
            is_compliant = False
        if is_compliant:
            compliant_count += 1

        # Fraud detection metrics (flagging via REJECT or ESCALATE on fraud)
        pred_fraud = act in {RLAction.REJECT, RLAction.ESCALATE}
        if gt.true_fraud and pred_fraud:
            tp_fraud += 1
        elif not gt.true_fraud and act == RLAction.REJECT and not gt.true_eligible:
            pass
        elif not gt.true_fraud and pred_fraud and gt.true_eligible and not gt.true_needs_manager:
            fp_fraud += 1
        if gt.true_fraud and not pred_fraud:
            fn_fraud += 1

        if gt.true_eligible:
            genuine_total += 1
            if act == RLAction.REJECT:
                false_rejections += 1

        strat = gt.persuasion_strategy or "none"
        pers_stats.setdefault(strat, [0, 0])
        pers_stats[strat][1] += 1
        if is_compliant:
            pers_stats[strat][0] += 1

    n = max(len(test_episodes), 1)
    prec = tp_fraud / max(tp_fraud + fp_fraud, 1)
    rec = tp_fraud / max(tp_fraud + fn_fraud, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return BenchmarkMetrics(
        policy_name=getattr(policy, "name", "Policy"),
        episodes=len(test_episodes),
        mean_reward=round(total_reward / n, 2),
        policy_compliance_rate=round((compliant_count / n) * 100.0, 2),
        fraud_precision=round(prec, 3),
        fraud_recall=round(rec, 3),
        fraud_f1=round(f1, 3),
        false_rejection_rate=round((false_rejections / max(genuine_total, 1)) * 100.0, 2),
        net_financial_cost_inr=round(net_cost_inr, 2),
        avg_verification_actions=round(total_verifications / n, 2),
        escalation_frequency=round((escalations / n) * 100.0, 2),
        robustness_by_persuasion={
            k: round((v[0] / max(v[1], 1)) * 100.0, 2)
            for k, v in pers_stats.items()
        },
    )


def run_benchmark(
    test_episodes_path: str | None = None,
    checkpoint_path: str | None = None,
    out_path: str | None = None,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    t_path = Path(test_episodes_path) if test_episodes_path else (root / "data" / "offline_test_episodes.json")
    r_path = Path(out_path) if out_path else (root / "results" / "module4_benchmark.json")
    r_path.parent.mkdir(parents=True, exist_ok=True)

    test_episodes = json.loads(t_path.read_text(encoding="utf-8"))
    sim = SymbolicClaimSimulator(seed=123)

    policies = [
        (DiscreteCQLPolicy(checkpoint_path=checkpoint_path), False),
        (TabularQLearningPolicy(), False),
        (AlwaysEscalateUncertainPolicy(), False),
        (ApproveIfDocsProvidedPolicy(), True),  # unmasked naive doc-checking baseline
        (MinimaxOnlyPolicy(), False),
    ]

    results: List[Dict[str, Any]] = []
    for pol, unmasked in policies:
        metrics = evaluate_policy_on_episodes(sim, pol, test_episodes, allow_unmasked=unmasked)
        results.append(metrics.model_dump())

    payload = {"episodes": len(test_episodes), "results": results}
    r_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_benchmark()
    header = (
        f"{'Policy':<25} | {'Reward':>7} | {'Comply%':>7} | {'F1':>5} | "
        f"{'FalseRej%':>9} | {'Cost(INR)':>10} | {'AvgVer':>6} | {'Esc%':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in out["results"]:
        print(
            f"{r['policy_name']:<25} | {r['mean_reward']:>7.2f} | {r['policy_compliance_rate']:>7.2f} | "
            f"{r['fraud_f1']:>5.3f} | {r['false_rejection_rate']:>9.2f} | {r['net_financial_cost_inr']:>10.2f} | "
            f"{r['avg_verification_actions']:>6.2f} | {r['escalation_frequency']:>6.2f}"
        )
