"""CLI Demo Runner for Module 1 -> Module 2 across all 9 scenarios."""

import json
from pathlib import Path

from module1.module1_pipeline import Module1Engine
from module1.schemas import CaseState, NLUOutput, UncertaintyState
from module2.module2_pipeline import Module2Engine


def main():
    root = Path(__file__).resolve().parent
    scenarios = json.loads((root / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
    m1 = Module1Engine()
    m2 = Module2Engine()

    header = (
        f"{'Scenario':<36} | {'Plan':<44} | {'Executed':<22} | {'Next Interactive':<26} | {'Status'}"
    )
    print(header)
    print("-" * len(header))

    for scen in scenarios:
        cs = CaseState.model_validate(scen["case_state"])
        nlu = NLUOutput.model_validate(scen["nlu_output"])
        unc = UncertaintyState.model_validate(scen["uncertainty_state"])
        m1_out = m1.run_turn(cs, nlu, unc, compute_plain_baseline=False)
        cs, m2_out = m2.plan_and_step(cs, m1_out, unc)

        plan_str = " -> ".join(m2_out.planned_steps)
        if len(plan_str) > 44:
            plan_str = plan_str[:41] + "..."
        exec_str = ",".join(e.action_name for e in m2_out.executed_steps)
        if len(exec_str) > 22:
            exec_str = exec_str[:19] + "..."
        next_act = m2_out.next_interactive_action.name if m2_out.next_interactive_action else "-"
        status = "TERMINAL" if m2_out.is_terminal else ("AWAIT_INPUT" if next_act != "-" else "BLOCKED")
        print(
            f"{scen['scenario_id']:<36} | {plan_str:<44} | {exec_str:<22} | {next_act:<26} | {status}"
        )


if __name__ == "__main__":
    main()
