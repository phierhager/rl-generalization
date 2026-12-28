"""Check the completion portfolio only on previously disclosed environments."""

import argparse
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import temporal_portfolio_panel as temporal
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.completion_portfolio_learner import completion, restore
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.motion_portfolio_freeze import SETTINGS as MOTION
from wide_transfer.motion_portfolio_learner import coverage
from wide_transfer.verify_completion_portfolio import verify


SETTINGS = dict(MOTION, **{
    f"completion_{law}": (temporal, "completion-portfolio-engineering", "dots_and_boxes", law, 1062360)
    for law in ("stationary", "dynamics", "observation", "actions")
})


def study(setting, output):
    seal = verify()
    design, namespace, family, regime, draw = SETTINGS[setting]
    panel = CompletionPortfolioEvaluation(namespace, design.FAMILIES, design.NativeEpisodes, design.regimes,
                                           design.oracle_bracket, design.enforced_floor)
    row = panel.case(family, regime, draw)
    trace, flags = row["learner"], row["mechanism"]
    if trace["spent"] != TOTAL or trace["blocked"] or trace["paid"]["loss"]:
        raise ValueError("an engineering check exceeded its protected budget or floor")
    if setting.startswith("refuse_") and (trace["initial"] is not None or trace["paid"]["task_commands"] or flags["exposed"]):
        raise ValueError("the portfolio acted without independent protection")
    if setting in ("remap", "companion"):
        if not flags["coverage_initial"] or not flags["coverage_clock"] or not flags["coverage_final"]:
            raise ValueError("the disclosed coverage proposal lost a recovery checkpoint")
        if setting == "remap" and not flags["layout_repair_certified"]:
            raise ValueError("the disclosed coverage remap failed to recertify")
    if setting == "history" and not (flags["window_initial"] and flags["window_clock"] and flags["window_final"]):
        raise ValueError("the disclosed history feedback was lost")
    if setting == "assignment" and not (flags["assignment_initial"] and flags["assignment_cutoff"]):
        raise ValueError("the disclosed assignment repair was lost")
    if setting.startswith("completion_"):
        if not (flags["completion_initial"] and flags["completion_clock"] and flags["completion_final"]):
            raise ValueError("the disclosed completion policy lost a checkpoint")
        if min(row["clock"]["value"], row["checkpoints"][str(RECOVERY)]["value"]) <= design.FAMILIES[family].baseline:
            raise ValueError("the disclosed completion policy gained nothing at a checkpoint")
        if setting == "completion_observation" and not flags["completion_repair_certified"]:
            raise ValueError("the disclosed concealed observations failed to exercise recertification")
    source = design.NativeEpisodes(family, regime, 0, "serialization")
    try:
        for record in trace["records"].values():
            if completion(record) or coverage(record):
                saved = json.dumps(record, sort_keys=True)
                restored = restore(json.loads(saved), source.interface)
                if json.dumps(restored.record(), sort_keys=True) != saved:
                    raise ValueError("a new policy record did not survive serialization")
    finally:
        source.close()
    output.mkdir(parents=True, exist_ok=True)
    repairs = (*trace.get("completion_repair", ()), *trace.get("layout_repair", ()))
    write_csv(output / "engineering.csv", [dict(
        setting=setting, family=family, regime=regime, draw=draw, lock=seal, coverage=flags.get("coverage_initial"),
        history=flags.get("window_initial"), assignment=flags.get("assignment_initial"),
        completion_offered=flags.get("completion_offered"), completion_initial=flags.get("completion_initial"),
        completion_clock=flags.get("completion_clock"), completion_final=flags.get("completion_final"),
        clock=row.get("clock", {}).get("value"), final=row["checkpoints"][str(RECOVERY)]["value"],
        first_repair=min((item["finish"] for item in repairs if item["certified"]), default=None),
        spent=trace["spent"], commands=trace["paid"]["task_commands"], loss=trace["paid"]["loss"],
    )])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))
