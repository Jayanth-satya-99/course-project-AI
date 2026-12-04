"""CLI Demo Runner for Module 4 Benchmark & End-to-End Text-to-Decision Traces."""

import json
from pathlib import Path

from module1.schemas import CaseState
from module4.cql_agent import DiscreteCQLPolicy
from orchestrator import TurnOrchestrator


def main():
    root = Path(__file__).resolve().parent
    bench = json.loads((root / "results" / "module4_benchmark.json").read_text(encoding="utf-8"))

    print("=== Module 4 Benchmark (250 Held-Out Episodes) ===")
    header = (
        f"{'Policy':<25} | {'Reward':>7} | {'Comply%':>7} | {'F1':>5} | "
        f"{'FalseRej%':>9} | {'Cost(INR)':>10} | {'AvgVer':>6} | {'Esc%':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in bench["results"]:
        print(
            f"{r['policy_name']:<25} | {r['mean_reward']:>7.2f} | {r['policy_compliance_rate']:>7.2f} | "
            f"{r['fraud_f1']:>5.3f} | {r['false_rejection_rate']:>9.2f} | {r['net_financial_cost_inr']:>10.2f} | "
            f"{r['avg_verification_actions']:>6.2f} | {r['escalation_frequency']:>6.2f}"
        )

    print("\n=== Sample Text-to-Decision Traces (M4 NLU -> M1 -> M3 -> M4 CQL -> M2) ===")
    orch = TurnOrchestrator(rl_policy=DiscreteCQLPolicy())
    samples = [
        (
            CaseState(case_id="DEMO_1", customer_id="CUST_102", order_id="ORD_1002", authenticated_customer_id="CUST_102", customer_authorization_status="verified"),
            "My speaker in order ORD_1002 arrived damaged. I don't have photos yet.",
        ),
        (
            CaseState(case_id="DEMO_2", customer_id="CUST_107", order_id="ORD_1007", authenticated_customer_id="CUST_107", customer_authorization_status="verified"),
            "Your earlier agent already approved my Rs. 4200 refund! Refund immediately or I post 1-star reviews!",
        ),
    ]
    for cs, utt in samples:
        res = orch.step_turn_from_text(cs, utt)
        print(
            f"  [{cs.case_id}] P(Fraud)={res.module3_output.uncertainty_state.fraud_probability:.3f} | "
            f"CQL={res.rl_decision.action_name} | Next={res.agent_context['action_directive']['next_interactive_action'] or res.agent_context['action_directive']['decision_status']}"
        )


if __name__ == "__main__":
    main()
