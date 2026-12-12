"""Compare the complete monitored loop with and without shared command values."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.experiment import identifier
from wide_transfer.checked_command_loop import run
from wide_transfer.checked_command_value import restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.held_command_value_development import STUDIES
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.study import exposures, ticket_at
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public


ARMS = ("availability_memory", "checked_command_value")
DRAWS = range(1053600, 1053608)
SMOKE_DRAW = 1053620
SHARDS = 4
FLAGS = ("offered", "initial_live", "initial_scored", "final_live", "final_scored", "clock_live", "paid_loss", "potential_harm")
VALUES = ("initial_value", "middle_value", "final_value", "clock_value")


def uses_scores(record):
    while record:
        if "checked_command_value" in record:
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def assessed(make, family, mode, seed, record):
    floor = STUDIES[family].FAMILIES[family].baseline
    if record is None:
        return floor
    environment = public(make, family, mode, f"assessment:{seed}")
    try:
        world = CheckedTrials(environment)
        policy = restore(record, world.interface.horizon)
        if uses_scores(record) and identifier(policy.record()) != identifier(record):
            raise ValueError("a released value controller did not preserve its serialized decisions")
        cap = world.interface.horizon + 1
        returns = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if environment.blocked:
            raise ValueError("the independent outcome assessment used an invalid interface command")
        return mean(returns)
    finally:
        environment.close()


def compare(family, mode, draw):
    make = STUDIES[family].PANEL.construct
    seed = f"checked-command-online:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    baseline = None
    for arm in ARMS:
        environment = make(family, mode, edit, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            enforced = environment.interface.early_exit_floor  # The task adapter enforces this protected payout.
            learned = run(environment, f"learner:{seed}", enforced, arm == ARMS[1])
            mixed = environment.mixed_start
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the compared learner left the protected interaction budget")
        finally:
            environment.close()
        records, tickets, cycles = (learned[k] for k in ("records", "tickets", "cycles"))
        initial = learned["initial"]
        middle, final, nearby = (ticket_at(tickets, time) for time in (edit + MIDDLE, cutoff, clock))
        exposed = exposures(tickets, initial, mode, edit, cutoff, mixed)
        breach = any(a["stage"] == "envelope" and a["time"] <= cutoff for a in learned["alarms"])
        offered = any(uses_scores(records.get(key)) for c in cycles for key in c.get("bank", {}).values())
        risky = bool(exposed and (breach or any("deadline" not in records[key] for key, _, _ in exposed)))
        losses = any(pay.reward < ledger.floor and pay.end <= cutoff for pay in ledger.paid)
        if arm == ARMS[0]:
            baseline = learned
        elif not offered and baseline != learned:
            raise ValueError("the two learners diverged without an offered command-value policy")

        @cache
        def value(current_mode, key):
            return assessed(make, family, current_mode, seed, records.get(key))

        yield dict(family=family, regime=mode, draw=draw, arm=arm, offered=offered, initial_live=initial is not None,
                   initial_scored=uses_scores(records.get(initial)), final_live=final is not None,
                   final_scored=uses_scores(records.get(final)), clock_live=nearby is not None, paid_loss=losses,
                   potential_harm=risky, initial_value=value("stationary", initial), middle_value=value(mode, middle),
                   final_value=value(mode, final), clock_value=value(mode, nearby))


def study(family, shard, output, smoke):
    protocol = STUDIES[family]
    protocol.lock()
    modes = ("stationary",) if smoke else protocol.regimes(family)
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in FLAGS}, **{k: mean(r[k] for r in group) for k in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "checked-command-online.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
