"""Test whether observed causes of early failure can improve protected discovery."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import episode, select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.program_bank_development import checked
from wide_transfer.protected_monitor_development import PublicFeatures, actions_to_probe
from wide_transfer.public_readout_development import RESETS, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.termination_proxy_development import LANDER, WORLDS as NUMERICAL
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {LANDER: NUMERICAL[LANDER], "bin_pack": LiveResponseEpisodes, "breakout": LiveResponseEpisodes}
REGIMES = ("stationary", "observation", "actions")
ARMS = ("ordinary", "viability_gate", "shuffled_gate")
DRAWS = range(1042600, 1042608)
SHARDS = 4
SHARED = 8192
FIT_LIMIT = 16384
FOLD_MINIMUM = 8


def public(make, family, regime, seed):
    world = make(family, regime, 0, seed)
    return expose_public(world) if world.interface.features else world


@dataclass(frozen=True)
class Split:
    feature: int
    level: float
    below: bool

    def rejects(self, states):
        low = states[..., self.feature] <= self.level
        return low if self.below else ~low


def records(trials, floor, fallback):
    for index, trial in enumerate(trials):
        before = trial.observation
        for remaining, action, outcome in trial.trace:
            if action != fallback and remaining > 1:
                yield index % 2, action, before, outcome.done and trial.returned <= floor
            before = outcome.observation


def propose(states, failure):
    if min(failure.sum(), (~failure).sum()) < FOLD_MINIMUM:
        return None
    limits = np.quantile(states, (0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95), axis=0)
    low = states[:, None, :] <= limits
    splits = np.stack((low, ~low), axis=-1)
    rejected_viable = splits[~failure].sum(axis=0)
    detected = splits[failure].sum(axis=0)
    ranks = np.where(rejected_viable == 0, detected, 0)
    threshold, feature, direction = np.unravel_index(ranks.argmax(), ranks.shape)
    if ranks[threshold, feature, direction] < FOLD_MINIMUM:
        return None
    return Split(int(feature), float(limits[threshold, feature]), direction == 0)


def valid(rule, states, failure):
    if min(failure.sum(), (~failure).sum()) < FOLD_MINIMUM:
        return False
    rejected = rule.rejects(states)
    return not rejected[~failure].any() and rejected[failure].sum() >= FOLD_MINIMUM


class Viability:
    def __init__(self, episode_records, actions):
        fold, command, observations, labels = zip(*episode_records, strict=True)
        self.features = PublicFeatures(observations)
        self.rules = {}
        feature_matrix = self.features(observations)
        fold, command, labels = np.asarray(fold), np.asarray(command), np.asarray(labels, dtype=bool)
        for action in actions:
            train = (command == action) & (fold == 0)
            check = (command == action) & (fold == 1)
            if (rule := propose(feature_matrix[train], labels[train])) is not None and valid(rule, feature_matrix[check], labels[check]):
                self.rules[action] = rule

    def route(self, world, actions, seed, shuffled):
        if shuffled:
            changed = dict(zip(actions, (*actions[1:], actions[0]), strict=True))
            rules = {changed[action]: rule for action, rule in self.rules.items()}
        else:
            rules = self.rules
        return Routed(world, self.features, actions, rules, seed)


class Routed:
    def __init__(self, world, features, actions, rules, seed):
        self.world, self.interface = world, world.interface
        self.actions, self.features, self.rules = actions, features, rules
        self.rng = Random(f"viable-alternatives:{seed}")
        self.changed, self.retreats = 0, 0

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        self.observation = self.world.reset()
        return self.observation

    def step(self, action):
        if action in self.rules:
            fields = self.features([self.observation])[0]
            if self.rules[action].rejects(fields):
                permitted = [command for command in self.actions if command not in self.rules or not self.rules[command].rejects(fields)]
                action = self.rng.choice(permitted) if permitted else self.interface.fallback
                self.changed += 1
                self.retreats += action == self.interface.fallback
        executed, outcome = self.world.step(action)
        self.observation = outcome.observation
        return executed, outcome

    def truncate(self):
        self.world.truncate()


def score(make, family, regime, seed, policy):
    audit = public(make, family, regime, f"audit:{seed}")
    try:
        approved = checked(audit, policy)
    finally:
        audit.close()
    world = public(make, family, regime, f"scoring:{seed}")
    try:
        protected = CheckedTrials(world)
        cap = world.interface.horizon + 1
        values = [episode(protected, protected.spent + cap, policy).returned for _ in range(RESETS)]
        return mean(values), approved
    finally:
        world.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"viability-discovery:{family}:{draw}"
    shared, gate = None, None
    for arm in ARMS:
        environment = public(make, family, mode, f"training:{seed}")
        try:
            world = CheckedTrials(environment)
            floor, fallback = world.interface.fixed_retreat, world.interface.fallback
            actions = actions_to_probe(world.interface)
            fit = ReplanningFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, SHARED, SHARED)
            digest = probe_digest(fit.trials)
            if shared is not None and shared != digest:
                raise ValueError("the viability arms did not share their initial trajectories")
            if shared is None:
                shared = digest
                gate = Viability(tuple(records(fit.trials, floor, fallback)), actions)
            routed = gate.route(world, actions, seed, arm == "shuffled_gate") if arm != "ordinary" and gate.rules else None
            first = len(fit.trials)
            fit.advance(routed if routed is not None else world, FIT_LIMIT, FIT_LIMIT - SHARED)
            bank = build_bank(fit)
            if environment.blocked or world.spent != FIT_LIMIT:
                raise ValueError("the viability comparison exceeded the protected budget")
        finally:
            environment.close()

        screen = public(make, family, mode, f"screening:{seed}")
        try:
            choice, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, bank[choice])
        later = fit.trials[first:]
        gains = [trial.returned for trial in later if trial.returned > floor]
        failed = sum(bool(trial.trace and trial.trace[-1][1] != fallback and trial.trace[-1][2].done and trial.returned <= floor)
                     for trial in later)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=shared, rules=len(gate.rules),
                   rerouted=routed.changed if routed else 0, fallback=routed.retreats if routed else 0,
                   common_rewards=sum(trial.returned > floor for trial in fit.trials[:first]),
                   later_rewards=len(gains), later_mean=mean(gains) if gains else None, failures=failed, trials=len(later),
                   approved=approved, released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              **{field: mean(r[field] for r in group) for field in
                                 ("rules", "rerouted", "fallback", "common_rewards", "later_rewards", "failures", "trials", "released")}))
    write_csv(output / "viability-discovery.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
