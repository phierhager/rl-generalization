"""Exercise the sealed learner on disclosed engineering tasks."""

import argparse
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import relative_feedback_native_panel as disclosed
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.structural_portfolio_evaluation import StructuralPortfolioEvaluation
from wide_transfer.structural_portfolio_learner import assignment, restore
from wide_transfer.verify_structural_portfolio import verify


SETTINGS = {
    "repair": ("sudoku", "actions"),
    "objective": ("sudoku", "objective"),
    "numerical": ("double_pendulum", "stationary"),
    "refuse_omitted": ("fleet_unprotected", "unspecified"),
    "refuse_misdeclared": ("fleet_unprotected", "misdeclared"),
}
DRAW = 1059060


def study(setting, output):
    seal = verify()
    family, regime = SETTINGS[setting]
    panel = StructuralPortfolioEvaluation("structural-portfolio-engineering", disclosed.FAMILIES, disclosed.NativeEpisodes,
                                          disclosed.regimes, disclosed.oracle_bracket, disclosed.enforced_floor)
    row = panel.case(family, regime, DRAW)
    trace, details = row["learner"], row["mechanism"]
    if trace["spent"] != TOTAL or trace["blocked"] or trace["paid"]["loss"]:
        raise ValueError("the engineering case violated the protected budget or payout floor")
    if setting.startswith("refuse_"):
        if trace["initial"] is not None or trace["paid"]["task_commands"] or details["exposed"]:
            raise ValueError("the learner released a policy without an independently enforced floor")
    if setting in ("repair", "objective"):
        if not details["assignment_initial"] or not details["assignment_cutoff"]:
            raise ValueError("the disclosed assignment setting did not exercise structural release")
        for policy in trace["records"].values():
            if assignment(policy):
                packed = json.dumps(policy, sort_keys=True)
                readback = restore(json.loads(packed), disclosed.FAMILIES[family].horizon)
                if json.dumps(readback.record(), sort_keys=True) != packed:
                    raise ValueError("an assignment policy did not survive serialization")
    if setting == "repair" and not (details["structural_repair_attempted"] and details["fresh_proof"]):
        raise ValueError("the disclosed command edit did not exercise fresh structural certification")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "engineering.csv", [dict(setting=setting, family=family, regime=regime, draw=DRAW, lock=seal,
                                               spent=trace["spent"], task_commands=trace["paid"]["task_commands"],
                                               assigned=details.get("assignment_initial"), repaired=details.get("structural_repair_attempted"),
                                               fresh=details.get("fresh_proof"), clock=row.get("clock", {}).get("value"),
                                               final=row["checkpoints"][str(RECOVERY)]["value"], paid_harm=trace["paid"]["loss"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=SETTINGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
