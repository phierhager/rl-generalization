"""Compare checked early-exit rules in the same protected explorer."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import DESIGNS, learn_guards, native, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.readout_policy_transfer_development import assess
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("cleaner", "dots_and_boxes", "sudoku")
REGIMES = ("stationary", "observation")
ARMS = ("ordinary", "random_alternative", "single_condition", "conjunctions")
DRAWS = range(1060300, 1060308)
SHARDS = 4
SMOKE = 1060360
SHARED = 4096


def early_exit(remaining, outcome, floor):
    return remaining > 2 and outcome.done and outcome.reward <= floor


def learn_rules(trials, actions, floor):
    examples = []
    for index, trial in enumerate(trials):
        observation = trial.observation
        for remaining, action, outcome in trial.trace:
            if action in actions and remaining > 2:
                examples.append((raw(observation), action, early_exit(remaining, outcome, floor), index % 2))
            observation = outcome.observation
    features, chosen, failed, fold = (np.asarray(column) for column in zip(*examples, strict=True))
    rules = {}
    for action in actions:
        selected = chosen == action
        labels = failed[selected]
        rules[action] = learn_guards(features[selected], np.zeros(len(labels)), labels, fold[selected], 0, 1)
    return rules


class Routed:
    def __init__(self, world, rules, actions, arm, seed):
        self.world, self.interface = world, world.interface
        self.actions, self.rules = actions, rules
        self.arm, self.rng = arm, Random(f"alternatives:{seed}")
        self.rerouted = 0

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        self.observation = self.world.reset()
        return self.observation

    def rejects(self, action, values):
        return any(all(values[index] == expected for index, expected in rule) for rule in self.rules.get(action, ())
                   if self.arm != "single_condition" or len(rule) == 1)

    def step(self, command):
        if command in self.rules and self.arm != "ordinary":
            values = raw(self.observation)
            if self.rejects(command, values):
                if self.arm == "random_alternative":
                    choices = [action for action in self.actions if action != command]
                else:
                    choices = [action for action in self.actions if not self.rejects(action, values)]
                if choices:
                    command = self.rng.choice(choices)
                    self.rerouted += 1
        executed, outcome = self.world.step(command)
        self.observation = outcome.observation
        return executed, outcome

    def truncate(self):
        self.world.truncate()


def case(family, regime, draw):
    seed = f"conjunctive-exploration:{family}:{draw}"
    common, rules = None, None
    for arm in ARMS:
        environment = native(family, regime, f"training:{seed}")
        ledger = PayoffObserver(environment)
        try:
            world = CheckedTrials(environment)
            interface = world.interface
            actions = tuple(action for action in interface.protected if action != interface.fallback)
            fit = PortfolioFit(world.interface, f"fit:{seed}", ledger.floor)
            fit.advance(world, SHARED, SHARED)
            digest = probe_digest(fit.trials)
            if common is None:
                common = digest
                rules = learn_rules(fit.trials, actions, ledger.floor)
            elif common != digest:
                raise ValueError("the explorer comparisons did not share their initial protected trajectories")
            start = len(fit.trials)
            routed = Routed(world, rules, actions, arm, seed)
            fit.advance(routed, BUDGET.fit, BUDGET.fit - SHARED)
            bank = build_bank(fit)
            if environment.blocked or world.spent != BUDGET.fit:
                raise ValueError("the matched explorer exceeded its protected catalogue or budget")
        finally:
            environment.close()
        ranking = native(family, regime, f"screen:{seed}")
        try:
            choice, _ = screen(CheckedTrials(ranking), bank, BUDGET.screen, BUDGET)
            if ranking.blocked:
                raise ValueError("the candidate screen exceeded its protected catalogue")
        finally:
            ranking.close()
        trials = fit.trials[start:]
        early_failures = sum(bool(trial.trace and trial.trace[-1][1] != interface.fallback
                                  and early_exit(trial.trace[-1][0], trial.trace[-1][2], ledger.floor)) for trial in trials)
        mask_arm = "full" if regime == "stationary" else "masked"
        paid = assess(family, seed, bank[choice].record(), mask_arm, (), [])
        paid["paid_loss"] |= any(outcome.reward < ledger.floor for outcome in ledger.paid)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=common,
                   single_rules=sum(len(rule) == 1 for group in rules.values() for rule in group),
                   paired_rules=sum(len(rule) == 2 for group in rules.values() for rule in group),
                   rerouted=routed.rerouted, trials=len(trials), early_failures=early_failures,
                   positive=sum(trial.returned > ledger.floor for trial in trials),
                   mean_length=mean(len(trial.trace) for trial in trials), selected=choice, **paid)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, mode in product(draws, modes) for row in case(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{name: sum(row[name] for row in group) for name in
                             ("approved", "paid_loss", "trials", "early_failures", "positive")},
                          **{name: mean(row[name] for row in group) for name in
                             ("value", "released", "rerouted", "single_rules", "paired_rules", "mean_length")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "conjunctive-exploration.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
