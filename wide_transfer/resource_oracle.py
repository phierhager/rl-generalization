"""Compare protected scheduling gains with instance-matched native optima."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from online_study.__main__ import read_records
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.resource_panel import FAMILIES, ResourceEpisodes, regimes
from wide_transfer.resource_study import DRAW_BASE, DRAWS, PANEL, lock
from wide_transfer.resource_witness import exact_starts


FAMILY = "job_shop"
TARGETS = (0.80, 0.90)
ERROR = 0.025


def ideals(draw):
    world = ResourceEpisodes(FAMILY, "stationary", 0, f"oracle:{PANEL.namespace}:{FAMILY}:{draw}")
    try:
        world.reset()
        task = world.task
        machines = np.asarray(task.state.ops_machine_ids)
        _, span = exact_starts(machines, task.nominal, False)
        _, completion = exact_starts(machines, task.nominal, True)
        floor = world.baseline
        work = max(task.job_loads.max(), max(task.machine_loads))
        return dict(draw=draw, span_cost=span, completion_cost=completion,
                    span_value=floor + (1 - floor) * float(work / span),
                    completion_value=floor + (1 - floor) * float(task.job_loads.sum() / completion))
    finally:
        world.close()


def produce(output):
    lock()
    output.mkdir(parents=True, exist_ok=True)
    rows = [ideals(draw) for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)]
    write_csv(output / "native-oracle-draws.csv", rows)
    write_csv(output / "native-oracle.csv", [dict(draws=len(rows), **{field: mean(r[field] for r in rows) for field in
              ("span_cost", "completion_cost", "span_value", "completion_value")})])


def read_optima(source):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = {int(r["draw"]): (float(r["span_value"]), float(r["completion_value"])) for r in rows}
    floor = FAMILIES[FAMILY].baseline
    expected = set(range(DRAW_BASE, DRAW_BASE + DRAWS))
    if len(rows) != DRAWS or set(values) != expected or any(not floor < v <= 1 for pair in values.values() for v in pair):
        raise ValueError("unverified set of oracle comparisons")
    return values


def checked_returns(directory):
    digest = lock()
    modes = regimes(FAMILY)
    expected = {(mode, draw) for mode in modes for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    returns = {}
    for path in sorted(directory.rglob(f"{FAMILY}-*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified scheduling results: {path.name}")
        for row in rows:
            mode = row["regime"]
            key = mode, row["draw"]
            learner = row["learner"]
            if row["family"] != FAMILY or key in returns or key not in expected or learner["spent"] != TOTAL or learner["blocked"]:
                raise ValueError(f"invalid or duplicate scheduling outcome: {key}")
            stage = "initial" if mode == "stationary" else str(RECOVERY)
            returns[key] = row["checkpoints"][stage]["value"]
    if set(returns) != expected:
        raise ValueError(f"missing {len(expected - returns.keys())} qualifying outcomes")
    return returns


def assess(returns, optima):
    modes = regimes(FAMILY)
    tail = ERROR / (2 * len(modes) * len(TARGETS))
    floor = FAMILIES[FAMILY].baseline
    width = 1 - floor
    for mode in modes:
        gains = [returns[mode, draw] - floor for draw in sorted(optima)]
        oracle = [(completion if mode == "objective" else span) - floor for _, (span, completion) in sorted(optima.items())]
        if any(not 0 <= value <= width for value in gains):
            raise ValueError(f"a protected scheduling return violates its registered payoff range: {mode}")
        exact = mode != "dynamics"
        for target in TARGETS:
            scaled = [(gain - target * bound + target * width) / ((1 + target) * width)
                      for gain, bound in zip(gains, oracle, strict=True)]
            lower = ((1 + target) * lower_mean(scaled, tail) - target) * width
            upper = ((1 + target) * (1 - lower_mean([1 - v for v in scaled], tail)) - target) * width
            yield dict(regime=mode, draws=len(gains), target=target, oracle_exact=exact,
                       learner_gain=mean(gains), oracle_gain_upper=mean(oracle), sample_gain_ratio=mean(gains) / mean(oracle),
                       margin_lower=lower, margin_upper=upper if exact else None,
                       gain_above_target=lower >= 0, gain_below_target=exact and upper < 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("oracle")
    native.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("compare")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--optima", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "oracle":
        produce(args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, list(assess(checked_returns(args.input), read_optima(args.optima))))
