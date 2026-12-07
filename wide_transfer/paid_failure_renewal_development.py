"""Test whether a protected terminal failure should end a fresh deployment lease."""

import argparse
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import available_feedback_study, knapsack_available_study, live_partial_repair_development
from wide_transfer import live_response_learner, partial_repair_study
from wide_transfer.certified_available_feedback import Continued
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.study import ticket_at


STUDIES = {"graph_coloring": partial_repair_study, "knapsack": knapsack_available_study,
           "connector": available_feedback_study}
REGIMES = ("stationary", "dynamics", "actions")
ARMS = ("registered", "retain_after_paid_failure")
DRAWS = range(1053300, 1053308)
SMOKE_DRAW = 1053320
SHARDS = 4
FLAGS = ("initially_certified", "fresh_certificate", "middle_live", "final_live", "clock_live", "has_paid_loss")
COUNTS = ("paid_losses", "guard_alarms", "distribution_alarms", "return_alarms", "completed_floor_events")
VALUES = ("middle_value", "final_value", "clock_value")


def covered_floor_failure(trial, candidate, interface):
    if trial.alarm is None or not trial.trace:
        return False
    remaining, action, outcome = trial.trace[-1]
    return (remaining > 1 and outcome.done and action != interface.fallback
            and trial.returned == outcome.reward == interface.fixed_retreat
            and any(isinstance(guard, Continued) for guard in candidate.guards.values()))


def retaining_deployment(original, covered):
    def record_trial(world, budget, candidate):
        trial = episode(world, budget, candidate)
        if covered_floor_failure(trial, candidate, world.interface):
            covered.append(trial.alarm[0])
            return replace(trial, alarm=None)
        return trial

    def deploy(world, candidate, proof, key, learned, budget, monitor, attempt):
        # The experiment supplies the independent floor enforcement for all three fixtures.
        if monitor is None and world.interface.can_preserve_retreat:
            with patch.object(live_response_learner, "episode", record_trial):
                return original(world, candidate, proof, key, learned, budget, monitor, attempt)
        return original(world, candidate, proof, key, learned, budget, monitor, attempt)

    return deploy


def compare(family, mode, draw):
    panel = STUDIES[family].PANEL
    seed = f"paid-failure-renewal:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    construct, deploy = panel.construct, live_response_learner.deploy
    baseline = None

    for arm in ARMS:
        covered, observer = [], []

        def observe(*args):
            world = construct(*args)
            observer.append(PayoffObserver(world))
            return world

        release = deploy if arm == "registered" else retaining_deployment(deploy, covered)
        with (patch.object(panel, "construct", observe), patch.object(live_response_learner, "deploy", release),
              patch.object(live_partial_repair_development, "deploy", release)):
            learned, _ = panel.learn(family, mode, seed, edit, True)
        if learned["spent"] != TOTAL or learned["blocked"] or len(observer) != 1:
            raise ValueError("the matched comparison left the registered action or time limits")
        ledger, = observer
        initial, tickets, alarms = (learned[k] for k in ("initial", "tickets", "alarms"))
        if baseline is None:
            baseline = learned, ledger.paid
        else:
            original, paid = baseline
            if not covered and (learned != original or ledger.paid != paid):
                raise ValueError("the matched traces diverged before a paid terminal failure")
            if covered:
                first = min(covered)
                if (initial != original["initial"] or ticket_at(tickets, first - 1) != ticket_at(original["tickets"], first - 1)
                    or not any(e["time"] == first and e["stage"] == "guard" for e in original["alarms"])
                    or [p for p in ledger.paid if p.end <= first] != [p for p in paid if p.end <= first]):
                    raise ValueError("the first changed guard had different preceding evidence")

        @cache
        def value(key):
            return panel.score(family, mode, seed, learned["records"].get(key))["value"]

        middle, final, nearby = (ticket_at(tickets, time) for time in (edit + MIDDLE, cutoff, clock))
        fresh = any(c.get("bank") and edit <= c["start"] <= c["finish"] <= cutoff and c["proof"]["bound"] > 0
                    for c in learned["cycles"])
        counts = {stage+"_alarms": sum(edit < a["time"] <= cutoff and a["stage"] == stage for a in alarms)
                  for stage in ("guard", "distribution", "return")}
        losses = sum(p.reward < ledger.floor and p.end <= cutoff for p in ledger.paid)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, initial=initial,
                   initially_certified=initial is not None, fresh_certificate=fresh, has_paid_loss=bool(losses), paid_losses=losses,
                   completed_floor_events=sum(t <= cutoff for t in covered), **counts,
                   middle_live=middle is not None, final_live=final is not None, clock_live=nearby is not None,
                   middle_value=value(middle), final_value=value(final), clock_value=value(nearby))


def study(family, shard, output, smoke):
    STUDIES[family].lock()
    modes = ("dynamics",) if smoke else REGIMES
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in (*FLAGS, *COUNTS)},
                          **{k: mean(r[k] for r in group) for k in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "paid-failure-renewal.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
