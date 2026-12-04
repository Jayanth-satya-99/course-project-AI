"""CLI Demo Runner for M1 <-> M3 <-> M2 TurnOrchestrator across all 9 scenarios."""

import json
from pathlib import Path

from module1.schemas import CaseState, NLUOutput
from orchestrator import TurnOrchestrator


def main():
    root = Path(__file__).resolve().parent
    scenarios = json.loads((root / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
    orch = TurnOrchestrator()

    header = (
        f"{'Scenario':<36} | {'P(Fraud)':>8} | {'P(Elig)':>7} | {'Integrity':<13} | "
        f"{'Safeguard':<9} | {'Top Driver':<32} | {'Decision'}"
    )
    print(header)
    print("-" * len(header))

    for scen in scenarios:
        cs = CaseState.model_validate(scen["case_state"])
        nlu = NLUOutput.model_validate(scen["nlu_output"])
        res = orch.step_turn(cs, nlu)
        m3 = res.module3_output
        m2 = res.module2_output
        drivers = m3.belief_history[-1].top_drivers if m3.belief_history else []
        top_drv = drivers[0][:32] if drivers else "-"
        decision = (
            m2.next_interactive_action.name
            if m2.next_interactive_action
            else (m2.executed_steps[-1].action_name if m2.executed_steps else "-")
        )
        print(
            f"{scen['scenario_id']:<36} | "
            f"{m3.uncertainty_state.fraud_probability:>8.3f} | "
            f"{m3.eligibility_probability:>7.3f} | "
            f"{m3.uncertainty_state.evidence_integrity_label:<13} | "
            f"{str(m3.unusual_case_safeguard_applied):<9} | "
            f"{top_drv:<32} | "
            f"{decision}"
        )


if __name__ == "__main__":
    main()
