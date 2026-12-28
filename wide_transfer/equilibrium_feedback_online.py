"""Measure live certification and repair for numerical feedback on disclosed tasks."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.experiment import identifier
from wide_transfer.checked_command_loop import run as run_reference
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.equilibrium_feedback_development import WORLDS
from wide_transfer.equilibrium_feedback_loop import restore, run, uses_equilibrium
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("checked_commands", "shared_probes", "equilibrium_feedback")
DRAWS = range(1056000, 1056008)
SHARDS = 8
SMOKE = 1056020
FLAGS = ("offered", "initial_live", "initial_equilibrium", "before_edit", "early_alarm", "fresh_repair",
         "fresh_certificate", "middle_live", "clock_live", "final_live", "final_equilibrium", "paid_loss")
VALUES = ("initial_value", "middle_value", "clock_value", "final_value", "live_fraction")


def score(make, family, mode, seed, record, floor):
    if record is None:
        return floor
    environment = expose_public(make(family, mode, 0, f"assessment:{seed}"))
    try:
        world = CheckedTrials(environment)
        cap = world.interface.horizon + 1
        policy = restore(record, cap - 1)
        if uses_equilibrium(record) and identifier(policy.record()) != identifier(record):
            raise ValueError("the live feedback record changed during restoration")
        returns = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if environment.blocked:
            raise ValueError("the independent outcome assessment used an invalid command")
        return mean(returns)
    finally:
        environment.close()


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"equilibrium-feedback-online:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    probe_control = None
    for arm in ARMS:
        environment = make(family, mode, edit, f"training:{seed}")
        ledger = PayoffObserver(environment)
        try:
            args = environment, f"learner:{seed}", environment.interface.early_exit_floor
            learned = run_reference(*args) if arm == ARMS[0] else run(*args, arm == ARMS[2])
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the comparison left the protected interaction or action budget")
        finally:
            environment.close()
        records, tickets, cycles, alarms = (learned[k] for k in ("records", "tickets", "cycles", "alarms"))
        initial = learned["initial"]
        before, middle, near, final = (ticket_at(tickets, t) for t in (edit - 1, edit + MIDDLE, clock, cutoff))
        offered = any(uses_equilibrium(records.get(key)) for cycle in cycles for key in cycle.get("bank", {}).values())
        repairs = [cycle for cycle in cycles if cycle.get("fresh_feedback") and cycle["finish"] <= cutoff]
        if arm == ARMS[1]:
            probe_control = learned, ledger.paid
        if arm == ARMS[2] and not offered and probe_control != (learned, ledger.paid):
            raise ValueError("the matched learners diverged without offering a feedback proposal")

        @cache
        def value(regime, key):
            return score(make, family, regime, seed, records.get(key), ledger.floor)

        active = sum(max(0, min(cutoff, ticket["end"]) - max(edit, ticket["start"])) for ticket in tickets)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, edit=edit, evaluation_clock=clock,
                   offered=offered, initial_live=initial is not None, initial_equilibrium=uses_equilibrium(records.get(initial)),
                   before_edit=before is not None, early_alarm=any(edit < alarm["time"] <= edit + EARLY for alarm in alarms),
                   fresh_repair=bool(repairs), fresh_certificate=any(cycle["proof"]["bound"] > 0 for cycle in repairs),
                   middle_live=middle is not None, clock_live=near is not None, final_live=final is not None,
                   final_equilibrium=uses_equilibrium(records.get(final)), paid_loss=any(p.reward < ledger.floor for p in ledger.paid),
                   initial_value=value("stationary", initial), middle_value=value(mode, middle), clock_value=value(mode, near),
                   final_value=value(mode, final), live_fraction=active / RECOVERY)


def study(family, shard, output, smoke):
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{field: sum(r[field] for r in group) for field in FLAGS},
                          **{field: mean(r[field] for r in group) for field in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "equilibrium-feedback-online.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
