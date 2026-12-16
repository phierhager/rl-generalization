"""Compare sealed Battleship releases with the exact public-information optimum."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import relative_feedback_native_panel as design
from wide_transfer.certified_feedback_switch_study import report
from wide_transfer.continual_evaluation import RECOVERY
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.study import ALPHA_GAIN


FAMILY = "battleship"
CHECKS = ("clock", "final")


def study(source, oracle, output):
    modes = design.regimes(FAMILY)
    floor = design.FAMILIES[FAMILY].baseline
    seal = design.lock()
    with oracle.open() as handle:
        reference = list(DictReader(handle))
    if (len(reference) != len(modes) or {r["regime"] for r in reference} != set(modes)
            or any(r["family"] != FAMILY or r["lock"] != seal or not floor < float(r["expected_payout"]) <= 1 for r in reference)):
        raise ValueError("the exact public-information oracle table does not match the sealed family")
    attainable = {r["regime"]: float(r["expected_payout"]) for r in reference}

    report(design, source, output, FAMILY)
    with (output / "cells.csv").open() as handle:
        harm = {r["regime"]: r["risk_pass"] == "True" for r in DictReader(handle)}
    measurements = defaultdict(list)
    for path in source.rglob(f"{FAMILY}-*.jsonl.gz"):
        _, records = verified_shard(path, seal)
        for r in records:
            mode = r["regime"]
            measurements[mode, "clock"].append(r["clock"]["value"])
            measurements[mode, "final"].append(r["checkpoints"][str(RECOVERY)]["value"])

    tail = ALPHA_GAIN / (2 * len(CHECKS) * len(modes))
    rows = []
    for mode in modes:
        optimum = attainable[mode]
        for check in CHECKS:
            values = measurements[mode, check]
            if len(values) != 256 or any(not floor <= value <= 1 for value in values):
                raise ValueError("the public oracle comparison requires every bounded qualification payout")
            normalized = [(value - floor) / (1 - floor) for value in values]
            scale = (1 - floor) / (optimum - floor)
            lower = scale * lower_mean(normalized, tail)
            upper = scale * (1 - lower_mean([1 - v for v in normalized], tail))
            rows.append(dict(family=FAMILY, regime=mode, checkpoint=check, draws=len(values), lock=seal,
                             oracle=optimum, payout=mean(values), gain_fraction=scale * mean(normalized),
                             lower_fraction=lower, upper_fraction=upper, registered_harm_pass=harm[mode],
                             lower_pass_80=lower >= .8, lower_pass_90=lower >= .9,
                             below_80=upper < .8, below_90=upper < .9))
    write_csv(output / "same-information-oracle-comparison.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
