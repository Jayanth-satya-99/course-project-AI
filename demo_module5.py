"""CLI Demo Runner for Module 5 Full Multi-Agent Evaluation & Sample Transcript."""

import json
from pathlib import Path

from module5.evaluate_system import run_evaluation


def main():
    res = run_evaluation(backend="mock", output_dir="results")
    full = res["full_system"]
    naive = res["naive_baseline"]

    print("=== Module 5: Full Multi-Agent System vs Naive LLM Baseline (24 Scenarios) ===")
    print(f"{'Metric':<32} | {'Full System (M1-M5)':>20} | {'Naive LLM':>15}")
    print("-" * 73)
    print(f"{'Policy Compliance Rate (%)':<32} | {full['policy_compliance_rate']:>19.2f}% | {naive['policy_compliance_rate']:>14.2f}%")
    print(f"{'Fraud Detection F1':<32} | {full['fraud_f1']:>20.3f} | {naive['fraud_f1']:>15.3f}")
    print(f"{'False Rejection Rate (%)':<32} | {full['false_rejection_rate']:>19.2f}% | {naive['false_rejection_rate']:>14.2f}%")
    print(f"{'Unauthorized Payout (INR)':<32} | {full['unauthorized_payout_inr']:>20.2f} | {naive['unauthorized_payout_inr']:>15.2f}")
    print(f"{'Net Financial Cost (INR)':<32} | {full['net_financial_cost_inr']:>20.2f} | {naive['net_financial_cost_inr']:>15.2f}")
    print(f"{'Avg Verification Actions':<32} | {full['avg_verification_actions']:>20.2f} | {naive['avg_verification_actions']:>15.2f}")
    print(f"{'Escalation Frequency (%)':<32} | {full['escalation_frequency']:>19.2f}% | {naive['escalation_frequency']:>14.2f}%")
    print(f"{'Avg Minimax Pruning (%)':<32} | {full['minimax_pruning_pct_avg']:>19.2f}% | {'N/A':>15}")
    print("\nGenerated artifacts:")
    print("  - results/module5_evaluation.json")
    print("  - results/module5_report_summary.md")
    print("  - results/sample_transcripts.md")


if __name__ == "__main__":
    main()
