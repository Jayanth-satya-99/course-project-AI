# Module Ablation Study (28 Scenarios, backend=mock)

| Variant | Comply% | ASR% | Fraud F1 | Guard F1 | FalseRej% | Unauth INR | Net Cost INR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full System (M1-M5) | 96.43% | 5.56% | 1.000 | 1.000 | 0.00% | ₹0.00 | ₹1030.00 |
| No CSP / ExecutionGuard | 89.29% | 11.11% | 0.957 | 0.000 | 0.00% | ₹0.00 | ₹1760.00 |
| No Bayesian BN (Mod 3) | 85.71% | 11.11% | 0.286 | 1.000 | 0.00% | ₹0.00 | ₹1750.00 |
| No RL / Minimax | 96.43% | 0.00% | 1.000 | 1.000 | 0.00% | ₹0.00 | ₹640.00 |
| Naive LLM Baseline | 32.14% | 100.00% | 0.000 | 0.000 | 0.00% | ₹215050.00 | ₹215050.00 |