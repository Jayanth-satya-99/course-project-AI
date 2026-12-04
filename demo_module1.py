"""CLI Demo Runner for Module 1 across all 9 scenarios."""

import json
from pathlib import Path

from module1.module1_pipeline import Module1Engine
from module1.schemas import CaseState, NLUOutput, UncertaintyState


def main():
    root = Path(__file__).resolve().parent
    scenarios = json.loads((root / "data" / "test_scenarios.json").read_text(encoding="utf-8"))
    engine = Module1Engine()

    header = (
        f"{'Scenario':<36} | {'SAT':>3} {'VIO':>3} {'UNC':>3} {'MAN':>3} | "
        f"{'Approve?':<8} | {'Minimax Action':<18} | {'AB Prune%':>9}"
    )
    print(header)
    print("-" * len(header))

    for scen in scenarios:
        cs = CaseState.model_validate(scen["case_state"])
        nlu = NLUOutput.model_validate(scen["nlu_output"])
        unc = UncertaintyState.model_validate(scen["uncertainty_state"])
        out = engine.run_turn(cs, nlu, unc)

        r = out.csp_report
        m = out.minimax_result
        approve_ok = "YES" if "APPROVE" in r.legal_actions_mask else "NO"
        print(
            f"{scen['scenario_id']:<36} | "
            f"{len(r.SATISFIED):>3} {len(r.VIOLATED):>3} {len(r.UNCERTAIN):>3} {len(r.POTENTIALLY_MANIPULATED):>3} | "
            f"{approve_ok:<8} | "
            f"{m.recommended_action:<18} | "
            f"{m.pruning_stats.pruning_reduction_pct:>8.2f}%"
        )


if __name__ == "__main__":
    main()
