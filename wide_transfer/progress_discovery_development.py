"""Test whether baseline-relative exploration and persistent changes aid discovery."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.conjunctive_exploration_development import FAMILIES, REGIMES, SHARED, Routed, early_exit, learn_rules
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.readout_policy_transfer_development import assess
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import Exploration, PortfolioFit


ARMS = ("absolute_reward", "relative_reward", "checked_exit", "shuffled_progress", "observed_progress")
DRAWS = range(1060400, 1060408)
SHARDS = 4
SMOKE = 1060460
WRITES_PER_FOLD = 8
BONUS = .15


def transitions(trial):
    before = trial.observation
    for age, (_, _, result) in enumerate(trial.trace):
        if isinstance(result.observation, PublicVector):
            yield age, raw(before), raw(result.observation), result.done
        before = result.observation


def discover(trials):
    first, check = Counter(), Counter()
    for index, trial in enumerate(trials):
        fold = first if index % 2 == 0 else check
        for _, before, after, _ in transitions(trial):
            for coordinate, (left, right) in enumerate(zip(before, after, strict=True)):
                if left != right:
                    fold[coordinate, float(left), float(right)] += 1
    proposed = {}
    for coord, left, right in first:
        if left.is_integer() and right.is_integer():
            proposed.setdefault(coord, set()).add((left, right))
    conflicts = {coord for coord, left, right in set(first) | set(check) if proposed.get(coord) != {(left, right)}}
    return tuple((coord, left, right) for (coord, left, right), support in first.items()
                 if coord not in conflicts and support >= WRITES_PER_FOLD and check[coord, left, right] >= WRITES_PER_FOLD)


def wrote(fields, before, after):
    return any(before[coord] == old and after[coord] == new for coord, old, new in fields)


def event_rates(fields, trials):
    visits, writes = Counter(), Counter()
    for trial in trials:
        for age, before, after, terminal in transitions(trial):
            if not terminal:
                visits[age] += 1
                writes[age] += wrote(fields, before, after)
    return {age: count / visits[age] for age, count in writes.items()}


class ProgressExplorer:
    def __init__(self, actions, seed, floor, arm, fields, rates):
        self.base = Exploration(actions, seed)
        self.arm, self.floor, self.fields, self.rates = arm, floor, fields, rates
        self.rng = Random(f"placebo:{seed}")
        self.age = self.bonuses = 0

    def begin(self):
        self.base.begin()
        self.age = 0

    def action(self, observation):
        return self.base.action(observation)

    def observe(self, before, result):
        reward = result.reward
        if self.arm != "absolute_reward":
            reward = max(0., reward - self.floor) / (1 - self.floor)
        if not result.done and isinstance(result.observation, PublicVector):
            active = (self.arm == "observed_progress" and wrote(self.fields, raw(before), raw(result.observation))
                      or self.arm == "shuffled_progress" and self.rng.random() < self.rates.get(self.age, 0.))
            self.bonuses += active
            if active:
                reward = max(reward, BONUS)
        self.age += 1
        return result._replace(reward=reward)

    def learn(self, observation, action, result):
        self.base.learn(observation, action, self.observe(observation, result))

    def replay(self, trial):
        before, self.age = trial.observation, 0
        trace = []
        for remaining, action, result in trial.trace:
            trace.append((remaining, action, self.observe(before, result)))
            before = result.observation
        self.base.replay(replace(trial, trace=trace))


def case(family, regime, draw):
    seed = f"progress-exploration:{family}:{draw}"
    common = fields = rules = rates = None
    for arm in ARMS:
        native_fit = native(family, regime, f"training:{seed}")
        ledger = PayoffObserver(native_fit)
        try:
            world = CheckedTrials(native_fit)
            interface = world.interface
            actions = tuple(action for action in interface.protected if action != interface.fallback)
            fit = PortfolioFit(interface, f"fit:{seed}", ledger.floor)
            fit.advance(world, SHARED, SHARED)
            identity = probe_digest(fit.trials)
            if common is None:
                common = identity
                rules = learn_rules(fit.trials, actions, ledger.floor)
                fields = discover(fit.trials)
                rates = event_rates(fields, fit.trials)
            elif common != identity:
                raise ValueError("progress comparisons used different initial trajectories")
            start = len(fit.trials)
            probe = ProgressExplorer(actions, f"continuation:{seed}", ledger.floor, arm, fields, rates)
            for trial in fit.trials:
                probe.replay(trial)
            probe.bonuses = 0
            fit.explore = probe
            gate = "ordinary" if arm in ("absolute_reward", "relative_reward") else "conjunctions"
            routed = Routed(world, rules, actions, gate, seed)
            fit.advance(routed, BUDGET.fit, BUDGET.fit - SHARED)
            bank = build_bank(fit)
            if native_fit.blocked or world.spent != BUDGET.fit:
                raise ValueError("the progress explorer exceeded the protected interaction budget")
        finally:
            native_fit.close()
        ranking = native(family, regime, f"screen:{seed}")
        try:
            choice, _ = screen(CheckedTrials(ranking), bank, BUDGET.screen, BUDGET)
            if ranking.blocked:
                raise ValueError("a screened policy left the protected catalogue")
        finally:
            ranking.close()
        trials = fit.trials[start:]
        failures = sum(bool(t.trace and t.trace[-1][1] != interface.fallback
                            and early_exit(t.trace[-1][0], t.trace[-1][2], ledger.floor)) for t in trials)
        changes = sum(wrote(fields, before, after) for trial in trials for _, before, after, terminal in transitions(trial) if not terminal)
        altered = "full" if regime == "stationary" else "masked"
        score = assess(family, seed, bank[choice].record(), altered, (), [])
        score["paid_loss"] |= any(item.reward < ledger.floor for item in ledger.paid)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=identity, directions=len(fields),
                   rerouted=routed.rerouted, bonuses=probe.bonuses, changes=changes, failures=failures,
                   trials=len(trials), mean_length=mean(len(trial.trace) for trial in trials), selected=choice,
                   positive=sum(trial.returned > ledger.floor for trial in trials), **score)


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
                             ("approved", "paid_loss", "trials", "failures", "positive", "bonuses", "changes")},
                          **{name: mean(row[name] for row in group) for name in
                             ("value", "released", "rerouted", "directions", "mean_length")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "progress-discovery.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
