"""Attribute third-panel Tiger harm to pure and mixed episode laws."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import typed_study
from wide_transfer.deployment_timing import verified_cases


def report(directory, output):
    rows = []
    for row in verified_cases(typed_study, directory, ("tiger",)):
        regime = row["regime"]
        mechanism = row["mechanism"]
        confirmed = [test for test in mechanism["risks"] if test["risk"] == "harm"]
        prior = any(test["regime"] == "stationary" for test in confirmed)
        pure = any(test["offset"] == 0 and test["regime"] != "stationary" for test in confirmed)
        mixed = any(test["offset"] > 0 for test in confirmed)
        rows.append(dict(regime=regime, draw=row["draw"], harm=bool(confirmed), before_shift=prior,
                         after_shift_pure=pure, mixed_episodes=mixed, mixed_only=mixed and not (prior or pure),
                         rollout_crossed_switch=mechanism["mixed"], alarm_recertification=mechanism["recertified"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    fields = ("harm", "before_shift", "after_shift_pure", "mixed_episodes", "mixed_only",
              "rollout_crossed_switch", "alarm_recertification")
    for regime in typed_study.REGIMES:
        group = [row for row in rows if row["regime"] == regime]
        summary.append(dict(regime=regime, n=len(group), **{field: sum(row[field] for row in group) for field in fields}))
    write_csv(output / "cue-harm.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)
