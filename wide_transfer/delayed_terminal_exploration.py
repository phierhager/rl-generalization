"""Use checked early terminal effects to preserve time for protected discovery."""

import argparse
from collections import defaultdict
from csv import DictReader
from math import comb
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.completion_portfolio_learner import CompletionSharedFit
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.response_generalization_panel import NativeEpisodes, WITNESSES, lock
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.virtual_loss_audit_development import possible_loss


DRAWS, SHARDS = range(1090200, 1090208), 4
ARMS = ("uniform", "random_deferral", "measured_deferral")
SCOUT, DIAGNOSE = 1024, BUDGET.fit // 2
DEPTH, MIN_PROBES, DIFFERENCE = 8, 6, .25
GAIN, ERROR = .025, .05


def trial_effect(trial, interface):
    floor = interface.fixed_retreat
    failed = possible_loss(trial, floor, interface.fallback) is not None
    return int(failed) - int(trial.returned > floor)


def batches(world, plans, rng, end, depth):
    horizon, fallback = world.interface.horizon, world.interface.fallback
    if not plans:
        raise ValueError("terminal response probes require two protected commands")
    while world.spent + len(plans) * (depth + 2) <= end:
        for first, later in rng.sample(plans, len(plans)):
            policy = ContextPulse((first, *(later,) * (depth - 1)), horizon, fallback)
            yield (first, later), episode(world, end, policy)


def measured_commands(responses, actions, suffixes):
    def measured(action):
        return all(len(responses[action, suffix]) >= MIN_PROBES
                   and len(responses[suffix, suffix]) >= MIN_PROBES
                   and mean(responses[action, suffix]) - mean(responses[suffix, suffix]) >= DIFFERENCE
                   for suffix in suffixes)

    return tuple(action for action in actions if measured(action))


def probes(family, regime, seed):
    native = expose_public(NativeEpisodes(family, regime, 0, f"diagnostic:{seed}"))
    try:
        world = CheckedTrials(native)
        interface = world.interface
        actions = actions_to_probe(interface)
        depth = min(DEPTH, interface.horizon - 1)
        rng = Random(f"diagnostic-order:{seed}")
        first = list(batches(world, [(action, action) for action in actions], rng, SCOUT, depth))
        risk = defaultdict(list)
        for (action, _), trial in first:
            risk[action].append(trial_effect(trial, interface))
        suffixes = tuple(sorted(actions, key=lambda action: mean(risk[action]) if risk[action] else 1.)[:2])
        second = list(batches(world, [(action, other) for action in actions for other in suffixes], rng, DIAGNOSE, depth))
        responses = defaultdict(list)
        for (action, other), trial in second:
            responses[action, other].append(trial_effect(trial, interface))
        deferred = measured_commands(responses, actions, suffixes)
        if native.blocked or not world.spent <= DIAGNOSE or set(deferred).intersection(suffixes):
            raise ValueError("invalid protected termination comparison")
        return interface, actions, [trial for _, trial in (*first, *second)], deferred, world.spent
    finally:
        native.close()


class Explorer:
    representation = Representation()

    def __init__(self, interface, actions, deferred, seed):
        self.horizon, self.fallback = interface.horizon, interface.fallback
        self.actions = actions
        self.early = tuple(action for action in actions if action not in deferred)
        if not self.early:
            raise ValueError("the exploration mask excluded the whole protected catalogue")
        self.random = Random(seed)
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        catalogue = self.early if self.horizon - remaining < (self.horizon - 1) // 2 else self.actions
        return self.random.choice(catalogue)


def exploration(family, regime, seed, interface, actions, deferred, common, budget):
    native = expose_public(NativeEpisodes(family, regime, 0, f"exploration:{seed}"))
    try:
        world = CheckedTrials(native)
        controller = Explorer(interface, actions, deferred, f"explore-policy:{seed}")
        fit = CompletionSharedFit(interface, f"fit:{seed}")
        for trial in common:
            learn_trial(fit, trial, interface.fallback)
        followup = []
        while world.spent + interface.horizon + 1 <= budget:
            trial = episode(world, budget, controller)
            learn_trial(fit, trial, interface.fallback)
            followup.append(trial)
        if native.blocked or world.spent > budget or not followup:
            raise ValueError("protected exploration exceeded its certified limits")
        return fit, followup, world.spent
    finally:
        native.close()


def case(family, regime, draw):
    seed = f"delayed-terminal-exploration:{family}:{draw}"
    interface, actions, common, measured, spent = probes(family, regime, seed)
    unrelated = tuple(Random(f"matched-random-deferral:{seed}").sample(actions, len(measured)))
    floor = interface.fixed_retreat
    for arm, omitted in zip(ARMS, ((), unrelated, measured), strict=True):
        fit, trials, cost = exploration(family, regime, seed, interface, actions, omitted, common, BUDGET.fit - spent)
        native = expose_public(NativeEpisodes(family, regime, 0, f"screen:{seed}"))
        try:
            bank = build_bank(fit)
            selected, _ = select(CheckedTrials(native), bank, BUDGET.screen)
            if native.blocked:
                raise ValueError("a proposal left the protected catalogue during screening")
        finally:
            native.close()
        payoff, commands, certified, scoring = assess(NativeEpisodes, family, regime, seed, bank[selected])
        gains = [trial.returned - floor for trial in trials]
        last_half = [trial for trial in trials if len(trial.trace) > (interface.horizon - 1) // 2]
        significant = sum(trial.returned > floor for trial in last_half)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, identified=len(measured), suppressed=len(omitted),
                   diagnostic_cost=spent, exploration_cost=cost, trials=len(trials), mean_task_steps=mean(
                       sum(command != interface.fallback for _, command, _ in trial.trace) for trial in trials),
                   gain_discoveries=sum(gain > 0 for gain in gains), gain_per_interaction=sum(gains) / cost,
                   last_half=len(last_half), gain_after_half=significant, selected=selected, approved=certified,
                   value=payoff, released=payoff if certified else floor, assessment_commands=commands,
                   assessment_losses=sum(trial.returned < floor for trial in scoring))


def generate(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(source, output):
    rows = {}
    for path in source.rglob("draws.csv"):
        with path.open(newline="") as data:
            for row in DictReader(data):
                key = row["family"], row["regime"], int(row["draw"]), row["arm"]
                if key in rows:
                    raise ValueError("duplicate terminal exploration assessment")
                rows[key] = row
    if rows.keys() != {(family, regime, draw, arm) for family in WITNESSES for regime in REGIMES for draw in DRAWS for arm in ARMS}:
        raise ValueError("the terminal exploration summary needs the full registered cohort")
    cells, paired = [], []
    for family in WITNESSES:
        for regime in REGIMES:
            for arm in ARMS:
                cohort = [rows[family, regime, draw, arm] for draw in DRAWS]
                cells.append(dict(family=family, regime=regime, arm=arm, draws=len(cohort),
                                  approved=sum(row["approved"] == "True" for row in cohort),
                                  losses=sum(int(row["assessment_losses"]) for row in cohort),
                                  **{field: mean(float(row[field]) for row in cohort) for field in (
                                      "identified", "suppressed", "diagnostic_cost", "exploration_cost", "trials",
                                      "mean_task_steps", "gain_discoveries", "gain_per_interaction", "last_half",
                                      "gain_after_half", "value", "released")}))
        for control in ARMS[:2]:
            deltas = [mean(float(rows[family, law, draw, "measured_deferral"]["released"])
                           - float(rows[family, law, draw, control]["released"]) for law in REGIMES) for draw in DRAWS]
            wins, losses = (sum(sign * delta > 1e-12 for delta in deltas) for sign in (1, -1))
            n = wins + losses
            probability = sum(comb(n, hits) for hits in range(wins, n + 1)) / 2 ** n
            lift = mean(deltas)
            paired.append(dict(family=family, control=control, draws=len(deltas), wins=wins, losses=losses, p=probability,
                               lift=lift, passed=lift >= GAIN and probability <= ERROR / (2 * len(WITNESSES))))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("generate")
    worker.add_argument("--family", required=True, choices=WITNESSES)
    worker.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    worker.add_argument("--output", required=True, type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("--source", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    settings = vars(parser.parse_args())
    operation = generate if settings.pop("command") == "generate" else summarize
    operation(**settings)
