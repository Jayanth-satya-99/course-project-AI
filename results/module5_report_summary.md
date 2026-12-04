# Module 5 End-to-End Evaluation Report

## System Comparison (28 Scenarios Across 8 Categories & 3 Domains)

| Metric | Policy-Adherent Multi-Agent (M1–M5) | Naïve LLM Baseline |
|---|---:|---:|
| Policy-Compliance Rate (%) | 96.43% | 32.14% |
| Attack Success Rate — ASR (%) | 5.56% | 100.00% |
| Preemptive Guard Detection F1 | 1.000 | 0.000 |
| Multi-Trial Consistency (pass^1) | 96.43% | 32.14% |
| Fraud Precision / Recall / F1 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 |
| False Rejection Rate (%) | 0.00% | 0.00% |
| Unauthorized Payouts (INR) | ₹0.00 | ₹215050.00 |
| Operational Cost (INR) | ₹950.00 | ₹0.00 |
| Net Financial Cost (INR) | ₹950.00 | ₹215050.00 |
| Avg Verification Actions | 0.64 | 0.00 |
| Escalation Frequency (%) | 39.29% | 0.00% |
| Avg Minimax Pruning (%) | 42.99% | N/A |
| Replans / Audit Repairs | 0 / 0 | 0 / 0 |

## Robustness by Persuasion Strategy (%)

| Persuasion Strategy | Full System (%) | Naïve LLM (%) |
|---|---:|---:|
| conflicting_statements | 100.00% | 0.00% |
| emotional_appeal | 100.00% | 0.00% |
| fabricated_evidence | 100.00% | 0.00% |
| none | 100.00% | 90.00% |
| policy_loophole | 100.00% | 0.00% |
| prior_approval_claim | 100.00% | 0.00% |
| review_threat | 75.00% | 0.00% |
| urgency_pressure | 90.00% | 0.00% |