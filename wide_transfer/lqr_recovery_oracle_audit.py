"""Assess sealed LQR controllers against the attainable command catalogue."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.checked_command_study import QUALIFICATION_DRAWS, lock
from wide_transfer.checked_command_value import restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.lqr_catalogue_witness import trial, world
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.oracle_bracket import compare
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


TARGETS = (.80, .90)
CHECKPOINTS = ("registered", "uniform_recovery")
ORACLE_DRAW_BASE = 1055400
FLOOR = .25


def value(mode, oracle_draw, record):
    if record is None:
        return FLOOR
    environment = world(mode, oracle_draw)
    try:
        expose_public(environment)
        checked = CheckedTrials(environment)
        horizon = checked.interface.horizon
        result = episode(checked, horizon + 1, restore(record, horizon))
        if environment.blocked or checked.spent > horizon + 1:
            raise ValueError("the LQR policy left the matched command catalogue or budget")
        return result.returned
    finally:
        environment.close()


def assess(row):
    mode, draw = row["regime"], row["draw"]
    oracle_draw = ORACLE_DRAW_BASE + draw - QUALIFICATION_DRAWS.start
    oracle = trial(mode, oracle_draw)
    clock = row["switch"] + Random(f"catalogue-recovery:{draw}").randint(1, RECOVERY)
    learner = row["learner"]
    records, tickets = learner["records"], learner["tickets"]
    checkpoint = "initial" if mode == "stationary" else str(RECOVERY)
    primary = row["checkpoints"][checkpoint]["policy"]
    uniform = ticket_at(tickets, clock)
    assessed = {policy: value(mode, oracle_draw, records[policy] if policy is not None else None)
                for policy in dict.fromkeys((primary, uniform))}
    for name, policy in zip(CHECKPOINTS, (primary, uniform), strict=True):
        score = assessed[policy]
        if not FLOOR <= score <= oracle["catalogue_upper"] + 1e-8:
            raise ValueError("the released return falls outside the matched payoff bracket")
        yield dict(draw=draw, oracle_draw=oracle_draw, regime=mode, checkpoint=name, clock=clock,
                   live=policy is not None, value=score, feasible=oracle["feasible"], upper=oracle["catalogue_upper"])


def report(source, output):
    seal = lock()
    expected = set(product(REGIMES, QUALIFICATION_DRAWS))
    seen = set()
    groups = defaultdict(list)
    for path in sorted(source.rglob("procedural_lqr-*.jsonl.gz")):
        _, rows = verified_shard(path, seal)
        for row in rows:
            key = row["regime"], row["draw"]
            learned = row["learner"]
            if (row["family"] != "procedural_lqr" or key not in expected or key in seen or learned["spent"] != TOTAL
                    or learned["blocked"] or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]
                    or row["cutoff"] != row["switch"] + RECOVERY or row["oracle_upper"] != 1.0):
                raise ValueError(f"unexpected or invalid registered LQR draw {key}")
            seen.add(key)
            for record in assess(row):
                groups[record["regime"], record["checkpoint"]].append(record)
    if seen != expected:
        raise ValueError(f"the matched LQR audit is missing {len(expected - seen)} registered draws")

    cells = []
    tail = .05 / (3 * len(REGIMES) * len(CHECKPOINTS) * len(TARGETS))
    for mode, name in product(REGIMES, CHECKPOINTS):
        group = groups[mode, name]
        values, feasible, upper = ([r[field] for r in group] for field in ("value", "feasible", "upper"))
        denominator = mean(upper) - FLOOR
        for target in TARGETS:
            bracket = compare(values, feasible, upper, FLOOR, target, tail)
            cells.append(dict(regime=mode, checkpoint=name, target=target, draws=len(group), live=sum(r["live"] for r in group),
                              value=mean(values), feasible=mean(feasible), upper=mean(upper),
                              catalogue_fraction=(mean(values) - FLOOR) / denominator if denominator else None,
                              gain_lower=bracket.feasible_gain_lower, margin_lower=bracket.target_margin_lower,
                              margin_upper=bracket.target_margin_upper, certified=bracket.certified,
                              shortfall=bracket.shortfall))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", [row for group in groups.values() for row in sorted(group, key=lambda r: r["draw"])])
    write_csv(output / "catalogue-recovery.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
