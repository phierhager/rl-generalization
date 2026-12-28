"""Compare detecting return degradation with detecting a preference reversal."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.assignment_portfolio_development import AssignmentBank, WORLDS as DISCLOSED
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {name: DISCLOSED[name] for name in ("graph_coloring", "sudoku", "ball_in_cup")}
REGIMES = ("stationary", "objective", "dynamics", "observation", "actions")
ARMS = ("incumbent_return", "relative_return")
DRAWS = range(1058800, 1058808)
SHARDS = 4
SMOKE = 1058860
CALIBRATION = 36
ALARM = 20.


def payment_pair(world, policies, end, rng):
    order = [0, 1]
    rng.shuffle(order)
    paid = [0., 0.]
    for index in order:
        paid[index] = episode(world, end, policies[index]).returned
    return tuple(paid)


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"assignment-objective-watch:{family}:{draw}"
    edit = Random(f"hidden-edit:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    environment = expose_public(make(family, mode, edit, f"training:{seed}"))
    ledger = PayoffObserver(environment)
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        fit = AssignmentBank(interface, f"fit:{seed}", interface.fixed_retreat, enable_feedback=False, method="competing_assignments")
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        bank = fit.bank()
        comparable = bank["whole_assignment"] is not bank["compact"] and bank["diverse_assignment"] is not bank["compact"]
        monitored, before, after = 0, [], []
        times = {arm: None for arm in ARMS}
        if comparable:
            policies = [DeadlineController(bank[name]) for name in ("whole_assignment", "diverse_assignment")]
            rng = Random(f"preference-probes:{seed}")
            cap = 2 * (interface.horizon + 1)
            used = min(CALIBRATION, (BUDGET.initial - world.spent) // cap)
            outcomes = [payment_pair(world, policies, BUDGET.initial, rng) for _ in range(used)]
            reference = Controller(Representation(), interface.fallback)
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            available = {
                "incumbent_return": SequentialRanks(f"incumbent:{seed}", [1 - original for original, _ in outcomes]),
                "relative_return": SequentialRanks(f"relative:{seed}", [alternate - original for original, alternate in outcomes]),
            }
            while world.spent + cap <= cutoff:
                start = world.spent
                original, alternate = payment_pair(world, policies, cutoff, rng)
                end = world.spent
                monitored += 1
                if end <= edit:
                    before.append((original, alternate))
                elif start >= edit:
                    after.append((original, alternate))
                scores = (1 - original, alternate - original)
                for arm, score in zip(ARMS, scores, strict=True):
                    if times[arm] is None and available[arm].observe(score) >= ALARM:
                        times[arm] = end
        if environment.blocked:
            raise ValueError("an objective comparison used a command outside the protected catalogue")
    finally:
        environment.close()

    def advantage(rows):
        return mean(variant - original for original, variant in rows) if rows else None

    for arm, alarm in times.items():
        yield dict(family=family, regime=mode, draw=draw, arm=arm, edit=edit, comparable=comparable, monitored=monitored,
                   alarm=alarm, false_before=bool(alarm is not None and (alarm <= edit or mode == "stationary")),
                   timely=bool(alarm is not None and mode != "stationary" and edit < alarm <= edit + EARLY),
                   deadline_alarm=bool(alarm is not None and mode != "stationary" and edit < alarm <= cutoff),
                   before_advantage=advantage(before), after_advantage=advantage(after),
                   after_incumbent=mean(r[0] for r in after) if after else None,
                   paid_loss=any(p.reward < ledger.floor for p in ledger.paid))


def study(family, shard, output, smoke):
    modes = ("stationary", "objective") if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [r for mode, draw in product(modes, draws) for r in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        flags = ("comparable", "false_before", "timely", "deadline_alarm", "paid_loss")
        values = ("before_advantage", "after_advantage", "after_incumbent")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in flags},
                          **{k: mean(v) if (v := [r[k] for r in group if r[k] is not None]) else None for k in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "assignment-objective-watch.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
