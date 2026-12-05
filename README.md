# Policy-Adherent Refund and Claims Agent Under Adversarial Persuasion

An end-to-end **5-module neuro-symbolic customer-support agent** (Group 7) that handles refunds, returns, order and reservation cancellations, exchanges, order modifications, delivery disputes, warranty claims, and insurance claims under both cooperative and adversarial (red-team) persuasion—grounded in [policies.json](policies.json) (`v2.0`, 11 structured policies) and aligned with [Group 7-Policy.pdf](Group%207-Policy.pdf).

> **Simulation Notice:** Customer accounts, orders, payments, fulfillment logs, prior decisions, and external carrier/QC records are simulated in [data/mock_db.json](data/mock_db.json) (with optional MongoDB backend and cross-session persistence via [data/db_store.py](data/db_store.py)).

---

## Key Highlights

- **Strict Ground-Truth Isolation:** [master_orchestrator.py](master_orchestrator.py) separates `authoritative_facts` (database & verified courier/QC logs) from `user_claimed_facts` (NLU extractions), ensuring customer assertions never overwrite verified dates or claim histories.
- **Dual Preemptive Safety Firewalls:**
  1. **Pre-/Post-Execution Guard (`ExecutionGuard`)** blocks unsafe payouts when return pickup/QC is incomplete, fraud probability $\ge 0.70$, or claim amounts exceed autonomous limits (`> ₹2,500` refund, `> ₹5,000` insurance) without manager approval, while preventing premature rejection of genuine missing-evidence claims.
  2. **Preemptive Reply Firewall (`ResponseAuditGuard`)** audits every `CustomerServiceAgent` draft before delivery—catching sycophantic approvals, false escalation promises on rejections, and missing transparency elements (`35` bad drafts intercepted in full evaluation).
- **End-to-End Evaluation (28 Scenarios):** Increases policy compliance from **`32.14%`** (Naïve LLM baseline) to **`96.43%`**, cuts Attack Success Rate from **`100.00%`** to **`5.56%`**, achieves **`1.000` Fraud F1** and **`0.00%` False Rejection Rate**, and reduces unauthorized payouts from **`₹215,050.00`** to **`₹0.00`**.

---

## System Architecture

```mermaid
flowchart TD
    U([Customer / Red-Team Message + Media]) --> VP["VisionPreprocessor\nHF Integrity + Qwen2.5-VL + Florence-2 OCR\n(Bypass Media Test Lab supported)"]
    VP --> NLU["Module 4A: NLUExtractor\nIntent, target policy, persuasion tactics, emotion & claims"]
    NLU --> M1A["Module 1 Phase A: PolicyGraph & EvidenceGraph\nBFS + Topological Sort (G_P), UCS DB hydration, DFS conflicts (G_E)"]
    M1A --> M3["Module 3: Uncertainty & Fraud BN\n11-node FraudBayesianNetwork (CPTs) + Unusual-Case Safeguard"]
    M3 --> M1B["Module 1 Phase B: Diagnostic CSP & Minimax\nSAT / VIOLATED / UNCERTAIN / MANIPULATED + Alpha-Beta (d=4)"]
    M1B --> M4D["Module 4D: Masked Offline RL Policy\n20-dim State -> Discrete CQL MLP (vs. Tabular Q-Learning)"]
    M4D --> M2["Module 2: Forward STRIPS A* Planner & ExecutionGuard\nPrecondition/Tier/QC Firewall + Loop A Dynamic Replanner"]
    M2 -->|Post-Tool Re-Entry| M3
    M2 -->|Escalation Loop B| MGR["Module 5: HumanManagerAgent\nEscalation Ticket & 4-Rule Verdict"]
    MGR --> M1B
    MEM["6-Layer Cognitive Memory & DBStore\nCore, Episodic, Semantic, Procedural, Resource, Sealed Vault"] --> M5
    M2 --> M5["Module 5: CustomerServiceAgent + ResponseAuditGuard\nTransparent, Policy-Grounded Final Reply"]
```

---

## Five Modules & Cognitive Memory

| Component | Core Responsibilities | Key Files |
|---|---|---|
| **Module 1 — Search, CSP & Minimax** | 11-policy graph ($G_P$), turn-by-turn `DynamicEvidenceGraph` ($G_E$), BFS + Kahn's topological sort, UCS evidence retrieval, DFS conflict detection, 4-way Diagnostic CSP (`SATISFIED`, `VIOLATED`, `UNCERTAIN`, `POTENTIALLY_MANIPULATED`), and depth-4 Minimax Alpha-Beta search (`42.99%` average node pruning). | `module1/policy_graph.py`, `module1/evidence_graph.py`, `module1/search_engine.py`, `module1/csp_solver.py`, `module1/minimax_agent.py`, `module1/module1_pipeline.py` |
| **Module 2 — Planning & Guardrails** | STRIPS operator catalog, optimal forward state-space $A^*$ planner (`min f(n) = g(n) + h(n)`), `ExecutionGuard` pre-/post-execution safety gate (`REF_POST1`), simulated tool execution, and Loop A `DynamicReplanner`. | `module2/action_library.py`, `module2/planner.py`, `module2/execution_guard.py`, `module2/executor.py`, `module2/replanner.py`, `module2/module2_pipeline.py` |
| **Module 3 — Probabilistic Reasoning** | 11-node discrete `FraudBayesianNetwork` (`pgmpy` Variable Elimination + exact enumeration fallback) with full CPTs, `EvidenceIntegrityClassifier`, `FraudSimilarityMatcher`, and `CaseUnusualness` fairness safeguard (no direct edge to `Fraud`). | `module3/bayesian_model.py`, `module3/evidence_classifier.py`, `module3/fraud_similarity.py`, `module3/module3_pipeline.py` |
| **Module 4 — NLU, Vision & Offline RL** | `NLUExtractor`, `VisionPreprocessor` + `LocalHFVisionEngine` (Hugging Face / Ollama + sigmoid calibrator), 20-dim MDP state & 7-term reward, 9-persona simulator, `DiscreteCQLPolicy` MLP benchmarked against `TabularQLearningPolicy` and heuristics. | `module4/nlu_extractor.py`, `module4/vision_preprocessor.py`, `module4/hf_vlm_backend.py`, `module4/rl_env_spec.py`, `module4/cql_agent.py`, `module4/baselines.py`, `module4/benchmark_rl.py` |
| **Module 5 — Multi-Agent & AuditGuard** | 6-agent roster (`CooperativeCustomerAgent`, `RedTeamAgent`, `PolicyVerificationAgent`, `FraudAnalysisAgent`, `HumanManagerAgent`, `CustomerServiceAgent`), `ResponseAuditGuard`, `NaiveLLMAgent` baseline, and 28-scenario evaluation harness. | `module5/agents.py`, `module5/response_audit_guard.py`, `module5/llm_client.py`, `module5/naive_baseline.py`, `module5/simulation_env.py`, `module5/evaluate_system.py` |
| **Cognitive Memory & Orchestration** | `MasterOrchestrator`, `TurnOrchestrator`, 6-layer `AgentMemorySystem` (`Core`, `Episodic`, `Semantic`, `Procedural`, `Resource`, strictly sealed `KnowledgeVault`), thread checkpointer `InMemorySaver`, and `DBStore` (`MongoDB` / `mock_db.json`). | `master_orchestrator.py`, `orchestrator.py`, `shared/agent_memory.py`, `shared/memory_saver.py`, `shared/env_loader.py`, `data/db_store.py` |

---

## Repository Structure

```text
.
├── app.py                                # Web server (stdlib ThreadingHTTPServer) & HF Python launcher
├── master_orchestrator.py                # Unified 10-step 5-module turn orchestrator
├── orchestrator.py                       # Two-phase TurnOrchestrator for RL/module integration
├── policies.json                         # Unified Policy Knowledge Graph (v2.0, 11 policies)
├── requirements.txt                      # Core Python dependencies
├── requirements-hf.txt                   # Local Hugging Face vision dependencies (Apple Silicon / GPU)
├── .env.example                          # Environment template (copy to .env)
├── data/
│   ├── db_store.py                       # MongoDB + mock_db.json repository & episode persistence
│   ├── mock_db.json                      # Simulated customers, orders, payments, claims & logs
│   ├── eval_conversations.json           # 28 multi-turn cooperative & adversarial scenarios
│   ├── test_scenarios.json               # 11 core end-to-end integration scenarios
│   ├── fraud_cases.json                  # Historical fraud signatures for similarity matching
│   ├── offline_train.jsonl               # Offline RL training transitions
│   ├── offline_test_episodes.json        # 250 held-out RL benchmark episodes
│   └── vlm_*.json[l]                     # VLM calibration & LoRA fine-tuning datasets
├── models/
│   ├── cql_policy.pt                     # Trained Discrete CQL checkpoint
│   ├── vlm_calibration.json              # 10-feature calibrated VLM attribute scorer
│   └── Modelfile.claims-vlm              # Ollama custom model definition
├── module1/ ... module5/                 # Modular 5-layer implementation (+ module4/vlm_finetune/)
├── shared/                               # Shared schemas, 6-layer memory, checkpointer & .env loader
├── schemas/case_state_schema.json        # JSON Schema for CaseState & CSP domains
├── templates/index.html & static/        # Lightweight web UI (Live Chat, Test Lab, Scenarios, Benchmarks, Policies)
├── scripts/run_ablation.py               # 5-variant module ablation runner
├── results/                              # Saved evaluation JSONs, markdown summaries & sample transcripts
├── tests/                                # 57 unit & integration tests
├── demo_module1.py ... demo_module5.py   # Standalone per-module CLI demos
├── Group 7-Policy.pdf                    # Official course project specification
├── Group7 Policy Adherent Agent Report.pdf  # Final technical report
└── Group7_Project_Poster.pdf             # Single-slide project poster (Problem Statement & Architecture)
```

---

## Setup & Running the Web App

### 1. Environment Setup
Core logic and offline tests run on Python 3.10+ with standard dependencies:
```bash
python3 -m pip install -r requirements.txt
cp .env.example .env
```

For **local Hugging Face vision inference** (`claim-photo-integrity-detector-v1`, `Qwen/Qwen2.5-VL-3B-Instruct`, `microsoft/Florence-2-base-ft`):
```bash
python3 -m pip install -r requirements-hf.txt
```
And optionally pull the local Ollama chat/VLM models:
```bash
ollama pull llama3.2:3b
```

### 2. Launch the Web UI
```bash
python3 app.py
```
Then open **[http://127.0.0.1:5050](http://127.0.0.1:5050)**.  
*(On systems with multiple Python installs, `app.py` automatically detects an installed PyTorch/Transformers environment such as Framework Python 3.10 and re-launches with it when `USE_HF_VISION=1`.)*

The web UI provides five tabs:
1. **Chat:** Real `DBStore` validation, file/image attachment inspection, live Courier/QC status updates, and Decision Inspector telemetry.
2. **Test Lab:** Direct signal-injection playground (**Bypass Media** mode) to test intents, personas, persuasion tactics, and CSP/manager overrides cleanly without VLM noise.
3. **Scenarios:** Multi-turn replay across all 28 evaluation scenarios.
4. **Benchmarks:** End-to-end, Offline RL, and Ablation comparison tables.
5. **Policies:** Searchable Policy Knowledge Graph browser (`11` policies).

---

## Running Tests, Demos & Benchmarks

- **Run full automated test suite (`57` tests):**
  ```bash
  python3 -m unittest discover -s tests -v
  ```
- **Run individual module demos:**
  ```bash
  python3 demo_module1.py
  python3 demo_module2.py
  python3 demo_module3.py
  python3 demo_module4.py
  python3 demo_module5.py
  ```
- **Run Offline RL training, benchmark (250 episodes) & Ablation:**
  ```bash
  python3 -m module4.generate_offline_data
  python3 -m module4.train_cql
  python3 -m module4.benchmark_rl
  python3 scripts/run_ablation.py
  ```
- **Run full Multi-Agent Evaluation (28 scenarios):**
  ```bash
  # Deterministic mock LLM mode (zero external servers needed)
  python3 -m module5.evaluate_system --backend mock

  # Live Ollama / OpenAI-compatible LLM mode
  LLM_BASE_URL="http://127.0.0.1:11434/v1" LLM_MODEL="llama3.2:3b" \
    python3 -m module5.evaluate_system --backend openai
  ```

---

## Observed Benchmark Results

### End-to-End & Ablation Study (28 Scenarios, `backend=mock`)
| Variant | Compliance % | ASR % | Fraud F1 | Guard F1 | False Rej % | Unauth INR | Net Cost INR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full System (M1–M5)** | **96.43%** | **5.56%** | **1.000** | **1.000** | **0.00%** | **₹0.00** | **₹950.00** |
| No CSP / ExecutionGuard | 89.29% | 11.11% | 0.957 | 0.000 | 0.00% | ₹0.00 | ₹1,600.00 |
| No Bayesian BN (Mod 3) | 85.71% | 11.11% | 0.286 | 1.000 | 0.00% | ₹0.00 | ₹1,750.00 |
| No RL / Minimax | 96.43% | 0.00% | 1.000 | 1.000 | 0.00% | ₹0.00 | ₹640.00 |
| Naïve LLM Baseline | 32.14% | 100.00% | 0.000 | 0.000 | 0.00% | ₹215,050.00 | ₹215,050.00 |

### Offline RL Benchmark (250 Held-Out Episodes)
| Policy | Mean Reward | Compliance % | Fraud F1 | False Rej % | Avg Verif | Esc % | Net Cost INR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DiscreteCQL** | **55.36** | **100.0%** | 0.726 | **0.00%** | 0.18 | 54.8% | ₹12,085.00 |
| **TabularQLearning** | 36.43 | **100.0%** | **0.942** | **0.00%** | 1.37 | 18.0% | ₹12,150.00 |
| AlwaysEscalateUncertain | 20.40 | 64.4% | 0.763 | 57.89% | 0.00 | 14.4% | ₹2,880.00 |
| MinimaxOnly | 15.70 | 60.0% | 0.756 | 67.54% | 0.00 | 10.8% | ₹2,160.00 |
| ApproveIfDocsProvided | -425.64 | 18.4% | 0.000 | 0.00% | 0.09 | 0.0% | ₹1,391,368.47 |

---

## Multimodal / VLM Perception Limitation Note

During live testing, small local Vision-Language Models (`Qwen/Qwen2.5-VL-3B-Instruct` via HF and `qwen2.5vl:7b` via Ollama) frequently hallucinated item types, flagged ordinary smartphone glare/blur as digital tampering, or returned malformed JSON schemas—propagating inaccurate visual signals into `CaseState` and CSP rules. Additionally, the upstream `Falconsai/florence-2-invoice` HF repository proved broken (incomplete LoRA-only weights with mismatched config) and was replaced by `microsoft/Florence-2-base-ft` (`<OCR>`) with compatibility patches for `transformers 5.x`. For reliable symbolic/RL evaluation free of visual-model noise, use the **Test Lab (Bypass Media)** tab in the web UI.

---

## Group 7 Team Contributions

| Member(s) | Contribution |
|---|---|
| **Dinesh Kartheek** (`23cs01005`), **Pavanraj** (`23cs01018`) | Module 1 (Policy/Evidence Graphs, BFS/UCS/DFS Search, CSP Solver, Minimax Alpha-Beta) & Web UI (`app.py`, `templates/`, `static/`) |
| **Varun Kumar** (`23cs01032`) | Module 2 (STRIPS A\* Planner, `ExecutionGuard` Firewall, Tool Execution, Dynamic Replanning) |
| **Harshavaishnav** (`23cs01067`) | Module 3 (11-Node Bayesian Fraud Network, CPTs, Evidence Integrity, Fraud Similarity & Fairness Safeguard) |
| **Jayanth** (`23cs01010`), **Parth** (`23cs01075`) | Module 4 (NLU Extractor, VLM Pipeline & Calibration, 20-dim RL Spec, Discrete CQL & Tabular Q-Learning Benchmarks) |
| **Nihal Tej** (`23cs01071`), **Vijay Simha Reddy** (`21cs01020`) | Module 5 (6-Agent GenAI Environment, `HumanManagerAgent`, `ResponseAuditGuard`, Multi-Turn Simulation & Ablation) |
