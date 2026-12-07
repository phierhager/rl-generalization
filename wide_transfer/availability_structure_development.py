"""Identify when anonymous public bits determine which commands can continue."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.resource_panel import ResourceEpisodes
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.spatial_search import view
from wide_transfer.structured_decisions import build_bank
from wide_transfer.success_reuse_development import INVENTORY, WORLDS as SUCCESS_WORLDS
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import Viability, public, records, score


WORLDS = {"bin_pack": LiveResponseEpisodes, "breakout": LiveResponseEpisodes,
          "job_shop": ResourceEpisodes, INVENTORY: SUCCESS_WORLDS[INVENTORY]}
REGIMES = ("stationary", "observation", "actions", "dynamics")
ARMS = ("ordinary", "independent_fields", "matched_fields")
DRAWS = range(1047100, 1047108)
SHARDS = 4
FIT_LIMIT = 2 * BUDGET.fit
VALIDATED_COMMANDS = 3
UNRESTRICTED_INTERVAL = 4


def fields(observation):
    if isinstance(observation, PublicVector):
        return observation.public[:len(observation.public) // 2]
    board = view(observation)
    return board.ravel() if board is not None else np.empty(0)


def binary(data):
    return (data == 0) | (data == 1)


def constraints(data, commands, subset, live, actions):
    edges = []
    for action in actions:
        used = subset & (commands == action)
        edges.append((data[used] == live[used, None]).all(axis=0))
    return np.asarray(edges)


def matched_blocks(samples, actions):
    folds, commands, observations, failed = zip(*samples, strict=True)
    observed_fields = [fields(observation) for observation in observations]
    if len(observed_fields[0]) < len(actions) or any(x.shape != observed_fields[0].shape for x in observed_fields):
        return (), 0
    data = np.asarray(observed_fields)
    train = np.asarray(folds) == 0
    commands, live = np.asarray(commands), ~np.asarray(failed, dtype=bool)
    for subset in (train, ~train):
        both = set(commands[subset & live]) & set(commands[subset & ~live])
        if len(both) < VALIDATED_COMMANDS:
            return (), 0
    fit = constraints(data, commands, train, live, actions)
    check = constraints(data, commands, ~train, live, actions)
    fit_bits = binary(data[train]).all(axis=0)
    check_bits = binary(data[~train]).all(axis=0)
    size = len(actions)
    compatible, discovery = [], 0
    for start in range(data.shape[1] - size + 1):
        block = slice(start, start + size)
        if not fit_bits[block].all() or perfect_matching(fit[:, block]) is None:
            continue
        discovery += 1
        if check_bits[block].all() and (match := perfect_matching(fit[:, block] & check[:, block])) is not None:
            compatible.append((block, match))
    return tuple(compatible), discovery


class MatchedFields:
    def __init__(self, world, actions, models, seed):
        self.world, self.interface = world, world.interface
        self.index = {action: i for i, action in enumerate(actions)}
        self.actions, self.models = np.asarray(actions), models
        self.random = Random(f"availability:{seed}")
        self.calls = self.changed = self.checks = self.contradictions = 0

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        self.observed = self.world.reset()
        return self.observed

    def truncate(self):
        self.world.truncate()

    def predict(self):
        data = fields(self.observed)
        votes = []
        for block, match in self.models:
            values = data[block]
            if len(values) != len(self.actions) or not binary(values).all():
                self.refute()
                return None
            viability = values[match.indices].astype(int)
            agrees = ~((viability[:, None] != values) & match.allowed).any(axis=1)
            votes.append(np.where(agrees, viability, -1))
        votes = np.asarray(votes)
        return np.where((votes == votes[:1]).all(axis=0), votes[0], -1)

    def refute(self):
        self.contradictions += 1
        self.models = ()

    def step(self, action):
        index = self.index.get(action)
        predicted = None
        if self.models and index is not None and self.world.remaining > 1:
            self.calls += 1
            predicted = self.predict()
            if predicted is not None and self.calls % UNRESTRICTED_INTERVAL and predicted[index] <= 0:
                preferred = self.actions[predicted == 1]
                if len(preferred):
                    action = int(self.random.choice(preferred))
                    self.changed += 1
        executed, outcome = self.world.step(action)
        self.observed = outcome.observation
        if predicted is not None and executed in self.index and (valid := predicted[self.index[executed]]) >= 0:
            self.checks += 1
            if bool(valid) != (not outcome.done or outcome.reward > self.interface.fixed_retreat):
                self.refute()
        return executed, outcome


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"action-availability:{family}:{draw}"
    common = None
    for arm in ARMS:
        environment = public(make, family, mode, f"training:{seed}")
        try:
            world = CheckedTrials(environment)
            interface = world.interface
            floor, fallback = interface.fixed_retreat, interface.fallback
            actions = actions_to_probe(interface)
            fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, BUDGET.fit, BUDGET.fit)
            digest = probe_digest(fit.trials)
            if common is not None and common != digest:
                raise ValueError("arms started from different protected experience")
            if common is None:
                common = digest
                samples = tuple(records(fit.trials, floor, fallback))
                independent = Viability(samples, actions)
                models, discovery = matched_blocks(samples, actions)
            probe = world
            if arm == "matched_fields" and models:
                probe = MatchedFields(world, actions, models, seed)
            elif arm == "independent_fields" and independent.rules:
                probe = independent.route(world, actions, seed, False)
            shared = len(fit.trials)
            fit.advance(probe, FIT_LIMIT, FIT_LIMIT - world.spent)
            bank = build_bank(fit)
            if environment.blocked or world.spent != FIT_LIMIT:
                raise ValueError("availability discovery exceeded the protected action or time budget")
        finally:
            environment.close()

        screen = public(make, family, mode, f"screen:{seed}")
        try:
            chosen, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, bank[chosen])
        later = fit.trials[shared:]
        failures = sum(bool(trial.trace and trial.trace[-1][1] != fallback and trial.trace[-1][2].done
                            and trial.returned <= floor) for trial in later)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest, discovery_blocks=discovery,
                   validated_blocks=len(models), independent_rules=len(independent.rules),
                   rerouted=getattr(probe, "changed", 0), checked=getattr(probe, "checks", 0),
                   contradicted=getattr(probe, "contradictions", 0), episodes=len(later), failures=failures,
                   rewarded=sum(trial.returned > floor for trial in later), approved=approved,
                   value=value, released=value if approved else floor)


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
                              **{key: mean(r[key] for r in group) for key in ("discovery_blocks", "validated_blocks",
                                 "independent_rules", "rerouted", "checked", "contradicted", "episodes", "failures",
                                 "rewarded", "value", "released")}))
    write_csv(output / "availability-structure.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
