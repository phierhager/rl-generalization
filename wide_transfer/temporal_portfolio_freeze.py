"""Check the temporal learner against disclosed engineering scenarios."""

import argparse
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import relative_feedback_native_panel as disclosed
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.structural_portfolio_learner import assignment
from wide_transfer.temporal_portfolio_evaluation import TemporalPortfolioEvaluation
from wide_transfer.temporal_portfolio_learner import restore, window
from wide_transfer.verify_temporal_portfolio import verify


SETTINGS = {
    "history": ("reused-feedback-probes", "double_pendulum", "stationary", 1059660),
    "assignment": ("structural-portfolio-engineering", "sudoku", "actions", 1059060),
    "refuse_omitted": ("temporal-portfolio-engineering", "fleet_unprotected", "unspecified", 1059860),
    "refuse_misdeclared": ("temporal-portfolio-engineering", "fleet_unprotected", "misdeclared", 1059860),
}


def study(setting, output):
    seal = verify()
    namespace, family, regime, draw = SETTINGS[setting]
    panel = TemporalPortfolioEvaluation(namespace, disclosed.FAMILIES, disclosed.NativeEpisodes, disclosed.regimes,
                                        disclosed.oracle_bracket, disclosed.enforced_floor)
    row = panel.case(family, regime, draw)
    trace, mechanism = row["learner"], row["mechanism"]
    if trace["spent"] != TOTAL or trace["blocked"] or trace["paid"]["loss"]:
        raise ValueError("the engineering scenario exceeded its budget or paid below the enforced floor")
    if setting.startswith("refuse_"):
        if trace["initial"] is not None or trace["paid"]["task_commands"] or mechanism["exposed"]:
            raise ValueError("the temporal learner released without independent floor enforcement")
    if setting == "history" and not (mechanism["window_initial"] and mechanism["window_clock"] and mechanism["window_final"]
                                     and mechanism["calibrated_before_edit"] and trace["probe_calibration"] > 0):
        raise ValueError("the disclosed feedback setting did not exercise release and protected calibration")
    if setting == "assignment" and not (mechanism["assignment_initial"] and mechanism["assignment_cutoff"]
                                        and mechanism["structural_repair_attempted"] and mechanism["fresh_proof"]):
        raise ValueError("the disclosed command edit did not exercise checked structural repair")
    for record in trace["records"].values():
        if window(record) or assignment(record):
            packed = json.dumps(record, sort_keys=True)
            rebuilt = restore(json.loads(packed), disclosed.FAMILIES[family].horizon)
            if json.dumps(rebuilt.record(), sort_keys=True) != packed:
                raise ValueError("a checked temporal or assignment policy did not survive serialization")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "engineering.csv", [dict(setting=setting, family=family, regime=regime, draw=draw, lock=seal,
                                               spent=trace["spent"], commands=trace["paid"]["task_commands"],
                                               first_live=next((ticket["start"] for ticket in trace["tickets"] if ticket["end"] > ticket["start"]), None),
                                               calibration=trace.get("initial_monitor_ready"), probe_cost=trace.get("probe_calibration"),
                                               window=mechanism.get("window_initial"), assignment=mechanism.get("assignment_initial"),
                                               clock=row.get("clock", {}).get("value"), final=row["checkpoints"][str(RECOVERY)]["value"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=SETTINGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
