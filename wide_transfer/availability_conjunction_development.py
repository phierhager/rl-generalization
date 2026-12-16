"""Test whether two jointly required public facts explain command availability."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.availability_structure_development import (FIT_LIMIT, REGIMES, SHARDS, WORLDS, MatchedFields,
                                                              binary, fields, matched_blocks)
from wide_transfer.core import select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_study import lock
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, records, score


ARMS = ("ordinary", "matched_fields", "single_literal", "conjunction")
DRAWS = range(1047500, 1047508)
PER_FOLD_CLASS = 4


@dataclass(frozen=True)
class Rules:
    single: np.ndarray
    pairs: np.ndarray
    required: np.ndarray

    def judge(self, truth):
        if truth[self.required].all():
            return 1
        if truth[self.single].any() or truth[self.pairs].all(axis=1).any():
            return -1
        return 0


def observed_rules(samples, actions):
    if not samples:
        return np.empty(0, dtype=int), (), ()
    fold, command, observations, failed = zip(*samples, strict=True)
    study = np.asarray([fields(observation) for observation in observations])
    fit = np.asarray(fold) == 0
    commands, live = np.asarray(command), ~np.asarray(failed, dtype=bool)
    binary_columns = binary(study).all(axis=0)
    varies = np.any(study[fit] == 0, axis=0) & np.any(study[fit] == 1, axis=0)
    columns = np.flatnonzero(binary_columns & varies)
    data = study[:, columns].astype(bool)
    literals = np.column_stack((data, ~data))
    singles, compound = [], []
    for action in actions:
        local = commands == action
        positives, negatives = local & live, local & ~live
        enough = min((label & group).sum() for label in (positives, negatives) for group in (fit, ~fit)) >= PER_FOLD_CLASS
        if not enough:
            singles.append(None)
            compound.append(None)
            continue
        options = np.flatnonzero(literals[positives & fit].all(axis=0))
        options = options[literals[np.ix_(positives & ~fit, options)].all(axis=0)]
        fit_failures = literals[np.ix_(negatives & fit, options)]
        check_failures = literals[np.ix_(negatives & ~fit, options)]
        single = options[~fit_failures.any(axis=0) & ~check_failures.any(axis=0)]
        fit_failed, check_failed = fit_failures.astype(np.int32), check_failures.astype(np.int32)
        fits = (fit_failed.T @ fit_failed == 0) & (check_failed.T @ check_failed == 0)
        pairs = options[np.column_stack(np.nonzero(np.triu(fits, 1)))]
        required = np.unique(np.r_[single, pairs.ravel()])
        singles.append(Rules(single, np.empty((0, 2), dtype=int), single) if len(single) else None)
        compound.append(Rules(single, pairs, required) if len(required) else None)
    return columns, tuple(singles), tuple(compound)


class LogicalFields(MatchedFields):
    def __init__(self, world, actions, columns, models, seed):
        super().__init__(world, actions, models, seed)
        self.columns = columns

    def predict(self):
        values = fields(self.observed)[self.columns]
        if not binary(values).all():
            self.refute()
            return None
        read = values.astype(bool)
        truth = np.r_[read, ~read]
        return np.asarray([rule.judge(truth) if rule is not None else -1 for rule in self.models])


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"availability-conjunction:{family}:{draw}"
    common = None
    for arm in ARMS:
        source = public(make, family, mode, f"training:{seed}")
        try:
            world = CheckedTrials(source)
            floor, fallback = world.interface.fixed_retreat, world.interface.fallback
            actions = actions_to_probe(world.interface)
            fit = ReplanningFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, BUDGET.fit, BUDGET.fit)
            digest = probe_digest(fit.trials)
            if common is None:
                common = digest
                evidence = tuple(records(fit.trials, floor, fallback))
                blocks, _ = matched_blocks(evidence, actions) if evidence else ((), 0)
                columns, singles, compound = observed_rules(evidence, actions)
                learned = {"single_literal": singles, "conjunction": compound}
            elif common != digest:
                raise ValueError("arms started from different protected experience")

            probe = world
            if arm == "matched_fields" and blocks:
                probe = MatchedFields(world, actions, blocks, seed)
            elif arm in learned and any(rule is not None for rule in learned[arm]):
                probe = LogicalFields(world, actions, columns, learned[arm], seed)
            start = len(fit.trials)
            fit.advance(probe, FIT_LIMIT, FIT_LIMIT - world.spent)
            bank = build_bank(fit)
            if source.blocked or world.spent != FIT_LIMIT:
                raise ValueError("the matched fit exceeded its protected action or time budget")
        finally:
            source.close()

        screen = public(make, family, mode, f"screen:{seed}")
        try:
            chosen, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, bank[chosen])
        later = fit.trials[start:]
        failed = sum(bool(t.trace and t.trace[-1][1] != fallback and t.trace[-1][2].done and t.returned <= floor)
                     for t in later)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest, matched_blocks=len(blocks),
                   single_commands=sum(rule is not None for rule in singles), compound_commands=sum(rule is not None for rule in compound),
                   compound_only=sum(all_rule is not None and single_rule is None for single_rule, all_rule in
                                     zip(singles, compound, strict=True)),
                   rerouted=getattr(probe, "changed", 0), checked=getattr(probe, "checks", 0),
                   contradictions=getattr(probe, "contradictions", 0), episodes=len(later), failures=failed,
                   rewarded=sum(t.returned > floor for t in later), approved=approved, value=value,
                   released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [r for draw in DRAWS[shard::SHARDS] for mode in REGIMES for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              **{key: mean(r[key] for r in group) for key in (
                                  "matched_blocks", "single_commands", "compound_commands", "compound_only",
                                  "rerouted", "checked", "contradictions", "episodes", "failures", "rewarded", "value", "released")}))
    write_csv(output / "availability-conjunction.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
