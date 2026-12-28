"""Measure startup delay after an independently certified policy is already available."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer import structural_portfolio_learner as learner
from wide_transfer.assignment_repair_development import WORLDS as ASSIGNMENT
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS as MONITORS, ATTEMPT_OFFSET, Monitor, deploy, save
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.span_checked_feedback_development import WORLDS as NUMERICAL
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


WORLDS = {"graph_coloring": ASSIGNMENT["graph_coloring"], "sudoku": ASSIGNMENT["sudoku"],
          "procedural_lqr": NUMERICAL["procedural_lqr"], "reacher": NUMERICAL["reacher"]}
ARMS = ("registered", "after_calibration", "during_calibration")
DRAWS = range(1059700, 1059708)
SHARDS = 4
SMOKE = 1059760


def run(environment, seed, arm):
    monitor_arm = MONITORS[1]
    interface = environment.interface
    actions = actions_to_probe(interface)
    reserve = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - reserve
    minimum = max(768, 8 * (interface.horizon + 1))
    bound = interface.early_exit_floor
    trace = {}
    if (arm == "registered" or not permits_exploration(interface, bound) or not interface.features
            or interface.horizon < 2 or not actions or training_end < BUDGET.fit + minimum):
        return learner.run(environment, seed, bound, monitor_arm), trace

    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0)
    try:
        released, _ = learner.fit_and_audit(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if released is not None:
            learned["initial"] = released[2]
            if arm == "during_calibration":
                monitor = InterleavedMonitor(world, seed, monitor_arm, trace)
            else:
                monitor = Monitor.fit(world, seed, monitor_arm)
                trace["ready"] = world.spent
            attempt = ATTEMPT_OFFSET
            while released is not None:
                attempt, alarm = deploy(world, *released, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                released, attempt = learner.fit_and_audit(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, released[0])
                if released is not None:
                    monitor = InterleavedMonitor(world, repair_seed, monitor_arm, {})
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", screen={},
                                          bank={"retreat": key}, proof=empty_proof("unverified_envelope"),
                                          goals=0, states=0, retained=0, forecast=None, fit_interactions=world.spent))
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    return dict(learned, spent=world.spent, blocked=environment.blocked), trace


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"initial-release-timing:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    registered = None
    for arm in ARMS:
        environment = make(family, mode, edit, f"training:{seed}")
        observer = PayoffObserver(environment)
        try:
            learned, trace = run(environment, f"learner:{seed}", arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the startup schedule left the protected interaction or command budget")
        finally:
            environment.close()
        records, tickets, cycles = (learned[k] for k in ("records", "tickets", "cycles"))
        identity = learned["initial"], cycles[0] if cycles else None
        if arm == "registered":
            registered = identity
        elif identity != registered:
            raise ValueError("the startup schedules changed the shared initial fit or gain audit")
        first = next((t["start"] for t in tickets if t["end"] > t["start"]), None)
        active_before_edit = sum(max(0, min(t["end"], edit) - t["start"]) for t in tickets if t["start"] < edit)
        first_cert = cycles[0]["finish"] if learned["initial"] is not None else None
        calibration = first_cert + learned["probe_calibration"] if arm == "registered" and first_cert is not None else trace.get("ready")

        @cache
        def payout(key, law):
            if key is None:
                return observer.floor
            native = expose_public(make(family, law, 0, f"evaluation:{seed}"))
            try:
                world = CheckedTrials(native)
                policy = learner.restore(records[key], world.interface.horizon)
                values = [episode(world, world.spent + world.interface.horizon + 1, policy).returned for _ in range(ASSESSMENT_RESETS)]
                if native.blocked:
                    raise ValueError("a released startup controller left the protected catalogue")
                return mean(values)
            finally:
                native.close()

        sampled, last = ticket_at(tickets, clock), ticket_at(tickets, cutoff)
        wrong_alarm = any(a["time"] < edit or mode == "stationary" for a in learned["alarms"])
        on_time = mode != "stationary" and any(edit < a["time"] <= edit + EARLY for a in learned["alarms"])
        yield dict(family=family, regime=mode, arm=arm, draw=draw, edit=edit, first_certificate=first_cert, first_live=first,
                   calibration_ready=calibration, active_before_edit=active_before_edit, false_alarm=wrong_alarm,
                   timely_alarm=on_time, live_at_edit=ticket_at(tickets, edit - 1) is not None,
                   initial_value=payout(learned["initial"], "stationary"), clock_value=payout(sampled, mode), final_value=payout(last, mode),
                   paid_harm=any(p.reward < observer.floor for p in observer.paid))


def study(family, shard, output, smoke):
    modes = ("actions",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        delays = [row["first_live"] - row["first_certificate"] for row in group if row["first_live"] is not None]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), delay=mean(delays) if delays else None,
                          **{key: sum(row[key] for row in group) for key in ("live_at_edit", "false_alarm", "timely_alarm", "paid_harm")},
                          **{key: mean(row[key] for row in group) for key in ("active_before_edit", "initial_value", "clock_value", "final_value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "initial-release-timing.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
