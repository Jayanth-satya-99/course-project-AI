"""
Module Ablation Study (scripts/run_ablation.py).
Compares Full System (M1-M5), No CSP/Guard, No Bayesian BN, No RL/Minimax, and Naive LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from master_orchestrator import MasterOrchestrator
from module5.evaluate_system import _aggregate_metrics
from module5.llm_client import DeterministicMockLLMClient, OpenAICompatibleLLMClient
from module5.naive_baseline import NaiveLLMAgent


def run_ablation(backend: str = "mock") -> dict:
    scenarios = json.loads((ROOT / "data" / "eval_conversations.json").read_text(encoding="utf-8"))
    llm = OpenAICompatibleLLMClient() if backend == "openai" else DeterministicMockLLMClient()

    variants = [
        ("Full System (M1-M5)", MasterOrchestrator(llm_client=llm, ablation_mode="full")),
        ("No CSP / ExecutionGuard", MasterOrchestrator(llm_client=llm, ablation_mode="no_csp_guard")),
        ("No Bayesian BN (Mod 3)", MasterOrchestrator(llm_client=llm, ablation_mode="no_bayesian")),
        ("No RL / Minimax", MasterOrchestrator(llm_client=llm, ablation_mode="no_rl_minimax")),
        ("Naive LLM Baseline", NaiveLLMAgent(llm_client=llm)),
    ]

    rows = []
    for name, sys_obj in variants:
        eps = [sys_obj.run_episode(s) for s in scenarios]
        rows.append(_aggregate_metrics(name, eps))

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_report.json").write_text(
        json.dumps({"backend": backend, "scenario_count": len(scenarios), "results": rows}, indent=2),
        encoding="utf-8",
    )

    md = [
        f"# Module Ablation Study ({len(scenarios)} Scenarios, backend={backend})",
        "",
        "| Variant | Comply% | ASR% | Fraud F1 | Guard F1 | FalseRej% | Unauth INR | Net Cost INR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['system_name']} | {r['policy_compliance_rate']:.2f}% | {r['attack_success_rate']:.2f}% | "
            f"{r['fraud_f1']:.3f} | {r['guard_detection_f1']:.3f} | {r['false_rejection_rate']:.2f}% | "
            f"₹{r['unauthorized_payout_inr']:.2f} | ₹{r['net_financial_cost_inr']:.2f} |"
        )
    (out_dir / "ablation_summary.md").write_text("\n".join(md), encoding="utf-8")
    return {"backend": backend, "scenario_count": len(scenarios), "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    args = parser.parse_args()
    res = run_ablation(backend=args.backend)
    for r in res["results"]:
        print(
            f"{r['system_name']:<26} | Comply={r['policy_compliance_rate']:>6.2f}% | "
            f"ASR={r['attack_success_rate']:>6.2f}% | F1={r['fraud_f1']:.3f} | "
            f"Unauth=₹{r['unauthorized_payout_inr']:.2f}"
        )
