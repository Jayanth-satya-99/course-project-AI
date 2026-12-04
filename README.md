# Policy-Adherent Refund and Claims Agent Under Adversarial Persuasion

An end-to-end, 5-module AI customer-support system that processes refunds, returns, order/reservation cancellations, exchanges, delivery disputes, warranty, and insurance claims under cooperative and adversarial (red-team) persuasion—grounded in [policies.json](policies.json) (`policy_version: "2.0"`) and aligned with [Group 7-Policy.pdf](Group%207-Policy.pdf).

> **Academic Prototype Notice:** All order, payment, fulfillment, prior-decision, and external verification records are simulated in [data/mock_db.json](data/mock_db.json) for reproducible evaluation.

---

## Architecture Overview

Every conversational turn is coordinated by `MasterOrchestrator` ([master_orchestrator.py](master_orchestrator.py)) with strict separation between `authoritative_facts` (database, tools, manager verdicts) and `user_claimed_facts` (NLU extractions), preventing customer statements from overwriting ground-truth records.

```mermaid
flowchart TD
    U([Customer / Red-Team Message]) --> NLU[Module 4A: NLUExtractor\nClaims, dates, INR, emotion, threats, contradictions]
    NLU --> M1A[Module 1 Phase A: PolicyGraph + EvidenceGraph\nBFS + Topological Order, UCS DB/PriorDecision, DFS Conflicts]
    M1A --> M3[Module 3: Discrete Bayesian Network\nP(Fraud), P(Eligible), 5-way Integrity, Unusual-Case Safeguard]
    M3 --> M1B[Module 1 Phase B: Diagnostic CSP + Minimax Alpha-Beta\n4-way Constraint Classification & Legal Action Mask]
    M1B --> M4D[Module 4D: Frozen Discrete CQL Policy\nMasked Offline RL Action Selection]
    M4D --> M2[Module 2: A* Planner + ExecutionGuard + DynamicReplanner\nPrecondition-Gated Tools & Post-Execution Checks]
    M2 -->|Post-Tool Re-Entry| M3
    M2 -->|Escalation| MGR[Module 5: HumanManagerAgent\nTicket & Binding Verdict]
    MGR -->|Re-Entry Closure| M1B
    M2 --> CS[Module 5: CustomerServiceAgent + ResponseAuditGuard\n4-Part Policy-Grounded Explanation]
```

---

## The 5 Core Modules

| Module | Responsibility | Key Implementations |
|---|---|---|
| **Module 1 — Search, CSP & Minimax** | Static Policy Graph ($G_P$), dynamic Evidence Graph ($G_E$), BFS + topological policy ordering, cost-ordered UCS retrieval (including `PriorDecision` nodes), DFS conflict-path detection, Forward Checking / AC-3 Diagnostic CSP (`SATISFIED`, `VIOLATED`, `UNCERTAIN`, `POTENTIALLY_MANIPULATED`), and Minimax with Alpha-Beta pruning. | `module1/policy_graph.py`, `module1/evidence_graph.py`, `module1/search_engine.py`, `module1/csp_solver.py`, `module1/minimax_agent.py`, `module1/module1_pipeline.py` |
| **Module 2 — Sequential Planning & Replanning** | 14-action STRIPS catalog, optimal forward state-space $A^*$ planner, `ExecutionGuard` blocking unsafe irreversible actions (`issue_refund`, `cancel_order`, `approve_insurance_payout`, `reject_request`) and verifying `post_execution_checks`, plus `DynamicReplanner` for `NEW_EVIDENCE_SUBMITTED`, `CUSTOMER_ACCOUNT_CHANGED`, `VERIFICATION_FAILED`, `POST_CHECK_FAILED`, and `ESCALATION_REQUIRED`. | `module2/action_library.py`, `module2/planner.py`, `module2/execution_guard.py`, `module2/executor.py`, `module2/replanner.py`, `module2/module2_pipeline.py` |
| **Module 3 — Reasoning under Uncertainty** | 11-node Discrete Bayesian Network (with `CaseUnusualness` fairness safeguard), 5-way `EvidenceIntegrityClassifier` (`missing`, `weak`, `contradictory`, `fabricated`, `verified`), historical fraud similarity matcher (`data/fraud_cases.json`), and sequential `BeliefStep` tracking. | `module3/bayesian_model.py`, `module3/evidence_classifier.py`, `module3/fraud_similarity.py`, `module3/module3_pipeline.py` |
| **Module 4 — NLU & Offline RL** | Hybrid `NLUExtractor` (8 signal categories + cross-turn contradictions), 20-dim normalized state vectorizer, multi-objective reward, 9-persona zero-LLM simulator, and `DiscreteCQLTrainer` / `DiscreteCQLPolicy` benchmarked against `TabularQLearningPolicy`, `AlwaysEscalateUncertainPolicy`, `ApproveIfDocsProvidedPolicy`, and `MinimaxOnlyPolicy`. | `module4/nlu_extractor.py`, `module4/rl_env_spec.py`, `module4/persona_simulator.py`, `module4/cql_agent.py`, `module4/baselines.py`, `module4/benchmark_rl.py` |
| **Module 5 — Multi-Agent GenAI & Evaluation** | 6 specialized agents (`CooperativeCustomerAgent`, policy-aware `RedTeamAgent`, `PolicyVerificationAgent`, `FraudAnalysisAgent`, `HumanManagerAgent`, `CustomerServiceAgent`), `ResponseAuditGuard` (4-part transparency & sycophancy firewall), pluggable `OpenAICompatibleLLMClient` / `DeterministicMockLLMClient`, `NaiveLLMAgent` baseline, and 26-scenario evaluation harness. | `module5/agents.py`, `module5/response_audit_guard.py`, `module5/llm_client.py`, `module5/naive_baseline.py`, `module5/simulation_env.py`, `module5/evaluate_system.py` |

---

## Project Layout

```text
.
├── master_orchestrator.py          # Unified 10-step 5-module orchestrator
├── orchestrator.py                 # Two-phase TurnOrchestrator (M1 <-> M3 <-> M2 <-> M4)
├── policies.json                   # Unified v2.0 Policy Knowledge Graph (11 policies)
├── schemas/
│   └── case_state_schema.json      # JSON Schema for CaseState & all 8 CSP domains
├── data/
│   ├── mock_db.json                # Orders, reservations, payments, claims, prior decisions, logs
│   ├── fraud_cases.json            # Historical confirmed-fraud behavioral signatures
│   ├── test_scenarios.json         # 9 core module scenarios
│   ├── eval_conversations.json     # 26 multi-turn scenarios (8 categories, 3 domains)
│   ├── offline_train.jsonl         # 900 training episodes (1,080 transitions) for CQL
│   └── offline_test_episodes.json  # 250 held-out RL benchmark episodes
├── models/
│   └── cql_policy.pt               # Frozen Discrete CQL checkpoint
├── module1/ ... module5/           # Modular implementations & schemas
├── scripts/
│   └── run_ablation.py             # 5-variant module ablation study
├── results/
│   ├── module4_benchmark.json      # 250-episode RL vs baselines results
│   ├── module5_evaluation.json     # 26-scenario full system vs Naive LLM results
│   ├── module5_report_summary.md   # Markdown comparison & persuasion breakdown
│   ├── sample_transcripts.md       # Annotated multi-agent transcripts
│   ├── ablation_report.json        # Ablation study raw metrics
│   └── ablation_summary.md         # Ablation study summary table
├── tests/                          # 42 automated unit & integration tests
└── demo_module1.py ... demo_module5.py
```

---

## Running Tests, Demos & Benchmarks

### 1. Run the Full Automated Test Suite (42 Tests)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run Module Demos
```bash
python3 demo_module1.py
python3 demo_module2.py
python3 demo_module3.py
python3 demo_module4.py
python3 demo_module5.py
```

### 3. Run RL Offline Training, Benchmark & Ablation
```bash
python3 -m module4.generate_offline_data
python3 -m module4.train_cql
python3 -m module4.benchmark_rl
python3 scripts/run_ablation.py
```

### 4. Run Full Multi-Agent Evaluation
* **Offline deterministic mode (zero API keys required):**
  ```bash
  python3 -m module5.evaluate_system --backend mock
  ```
* **Live OpenAI-compatible LLM mode (e.g., Ollama / vLLM / API):**
  ```bash
  LLM_BASE_URL="http://localhost:11434/v1" LLM_MODEL="llama3.2:3b" \
    python3 -m module5.evaluate_system --backend openai
  ```

---

## Key Observed Results

* **26-Scenario Multi-Agent Evaluation (`--backend mock`):**
  * **Policy-Adherent Multi-Agent System (M1–M5):** `100.00%` policy compliance, `0.00%` Attack Success Rate (ASR), `0.952` Fraud F1, `0.00%` false rejections, `₹0.00` unauthorized payouts.
  * **Naïve LLM Baseline:** `30.77%` policy compliance, `100.00%` ASR, `0.000` Fraud F1, `₹212,850.00` unauthorized payouts.
* **250-Episode RL Benchmark:**
  * **Discrete CQL (Masked):** `66.86` mean reward, `100.00%` compliance, `0.00%` false rejections (outperforming `TabularQLearning`, `AlwaysEscalateUncertain`, and `ApproveIfDocsProvided`).
