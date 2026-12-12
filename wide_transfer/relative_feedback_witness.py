"""Run independent native feasibility checks for the registered new families."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.relative_feedback_native_panel import FAMILIES, WITNESSES, feasible_values, lock, regimes


def study(family, regime, output):
    seal = lock()
    floor = FAMILIES[family].baseline
    values = []
    for draw in WITNESS_DRAWS:
        value, = feasible_values(family, regime, f"relative-native-witness:{family}:{draw}", 1)
        values.append(dict(family=family, regime=regime, draw=draw, value=value, success=value > floor, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", values)
    write_csv(output / "witness.csv", [dict(family=family, regime=regime, draws=len(values),
                                           success=sum(row["success"] for row in values),
                                           minimum=min(row["value"] for row in values),
                                           value=mean(row["value"] for row in values), lock=seal)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WITNESSES, required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("use a registered regime for the selected witness")
    study(**vars(args))
