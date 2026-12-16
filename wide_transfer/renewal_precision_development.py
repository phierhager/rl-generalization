"""Test live renewal when its valid gain bound is below the bisection resolution."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import certified_feedback_study, knapsack_available_study, live_response_learner, live_response_study
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.live_renewal_attribution import analytic_margin
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.structured_decisions import rollover as registered_rollover
from wide_transfer.study import exposures, ticket_at


STUDIES = {"breakout": live_response_study, "space_invaders": certified_feedback_study,
           "insert_peg": certified_feedback_study, "knapsack": knapsack_available_study}
ARMS = ("registered", "analytic")
DRAWS = range(1053100, 1053108)
SMOKE_DRAW = 1053120
SHARDS = 4
FLAGS = ("before_edit", "middle_live", "final_live", "clock_live", "any_paid_loss", "possible_deployment_harm")
TOTALS = ("paid_losses", "rescued_renewals", "rescued_before_edit", "return_alarms", "active_interactions")
VALUES = ("middle_value", "final_value", "clock_value")


def analytic_rollover(trials, policy, interface, attempt):
    proof = registered_rollover(trials, policy, interface, attempt)
    if proof is not None:
        return proof
    values = [trial.returned for trial in trials]
    floor = interface.fixed_retreat
    bound = analytic_margin(values, floor, attempt)
    if bound <= 0:
        return None
    missing = [float(policy.representation.start(trial.observation) not in policy.table) for trial in trials]
    return dict(bound=bound, upper=floor, returns=values, reference=[], missing=missing, alarm=None,
                reason="rolling", recovered_precision=True)


def compare(family, mode, draw):
    panel = STUDIES[family].PANEL
    seed = f"renewal-precision:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    original_construct = panel.construct
    baseline = None
    for arm, renew in zip(ARMS, (registered_rollover, analytic_rollover), strict=True):
        ledgers = []

        def observe(*args):
            world = original_construct(*args)
            ledgers.append(PayoffObserver(world))
            return world

        with patch.object(panel, "construct", observe), patch.object(live_response_learner, "rollover", renew):
            learned, mixed = panel.learn(family, mode, seed, edit, True)
        if len(ledgers) != 1 or learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("matched estimation exceeded the training constructor or budget")
        ledger, = ledgers
        tickets, records, alarms = learned["tickets"], learned["records"], learned["alarms"]
        rescues = [cycle["finish"] for cycle in learned["cycles"] if cycle["proof"].get("recovered_precision")]
        if baseline is None:
            baseline = learned, ledger.paid
        else:
            registered, paid = baseline
            if not rescues and (learned != registered or ledger.paid != paid):
                raise ValueError("the renewal changed a trace without a recovered proof")
            if rescues:
                first = rescues[0]
                before = [entry for entry in tickets if entry["end"] <= first]
                prior = [entry for entry in registered["tickets"] if entry["end"] <= first]
                if (before != prior or learned["initial"] != registered["initial"]
                    or [row for row in ledger.paid if row.end <= first] != [row for row in paid if row.end <= first]
                    or not any(event["time"] == first and event["stage"] == "return" for event in registered["alarms"])):
                    raise ValueError("the matched learners diverged before an arithmetic renewal")

        @cache
        def value(record):
            return panel.score(family, mode, seed, records.get(record))["value"]

        middle_key, final_key, clock_key = (ticket_at(tickets, time) for time in (edit + MIDDLE, cutoff, clock))
        exposed = exposures(tickets, learned["initial"], mode, edit, cutoff, mixed)
        breach = any(a["stage"] == "envelope" and a["time"] <= cutoff for a in alarms)
        risky = bool(exposed and (breach or any("deadline" not in records[key] for key, _, _ in exposed)))
        losses = sum(trial.reward < ledger.floor and trial.end <= cutoff for trial in ledger.paid)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, initial=learned["initial"],
                   before_edit=ticket_at(tickets, edit - 1) is not None, middle_live=middle_key is not None,
                   final_live=final_key is not None, clock_live=clock_key is not None, any_paid_loss=bool(losses),
                   paid_losses=losses, possible_deployment_harm=risky, rescued_renewals=sum(time <= cutoff for time in rescues),
                   rescued_before_edit=sum(time < edit for time in rescues),
                   return_alarms=sum(a["stage"] == "return" and a["time"] <= cutoff for a in alarms),
                   active_interactions=sum(max(0, min(cutoff, t["end"]) - max(edit, t["start"])) for t in tickets),
                   middle_value=value(middle_key), final_value=value(final_key), clock_value=value(clock_key))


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
                          **{key: sum(row[key] for row in group) for key in (*FLAGS, *TOTALS)},
                          **{key: mean(row[key] for row in group) for key in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "renewal-precision.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
