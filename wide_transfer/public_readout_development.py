"""Isolate numerical observation encoding in the same fitted-return controller."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.return_feedback_development import REGIMES, WORLDS, ReturnPolicy, dataset, features, fit_returns
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("existing_bank", "fixed_signs", "median_signs", "quartile_readout")
DRAWS = range(900420, 900426)
SHARDS = 3
RESETS = 32


class PublicVector(int):
    def __new__(cls, token, values):
        instance = super().__new__(cls, token)
        instance.public = values
        return instance


def expose_public(environment):
    encoder = environment.task.encoder
    read = encoder.read

    def observed(values, revision=False):
        current = np.asarray(values, dtype=float).ravel()
        delta = np.zeros_like(current) if encoder.previous is None else current - encoder.previous
        return PublicVector(read(values, revision), np.r_[current, delta])

    encoder.read = observed
    return environment


class Bins:
    def __init__(self, archive, levels):
        self.thresholds = np.quantile(archive, levels, axis=0).T
        self.width = self.thresholds.size

    def token(self, observation):
        if not isinstance(observation, PublicVector):
            return int(observation)
        indicators = (observation.public[:, None] > self.thresholds).ravel()
        return sum(int(bit) << index for index, bit in enumerate(indicators))


def encode_trials(trials, encoding):
    return [replace(trial, observation=encoding.token(trial.observation),
                    trace=[(remaining, action, outcome._replace(observation=encoding.token(outcome.observation)))
                           for remaining, action, outcome in trial.trace]) for trial in trials]


class EncodedPolicy(ReturnPolicy):
    def __init__(self, model, interface, actions, weights, encoding):
        super().__init__(model, interface, actions, weights)
        self.encoding = encoding

    def action(self, context, remaining, abort=False):
        return super().action((self.encoding.token(context[0]),), remaining, abort)


def fit_policy(trials, interface, actions, encoding):
    if encoding is not None:
        trials = encode_trials(trials, encoding)
        interface = replace(interface, features=encoding.width)
    rows = dataset(trials, interface, actions)
    model, _, weights, _ = fit_returns(rows, len(actions))
    policy = ReturnPolicy(model, interface, actions, weights) if encoding is None else EncodedPolicy(model, interface, actions, weights, encoding)
    return DeadlineController(policy)


def collect(make, family, mode, seed):
    source = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(source)
        interface = world.interface
        if not interface.features or not interface.can_preserve_retreat:
            raise ValueError("the readout study requires protected numerical trials")
        fit = ReplanningFit(interface, f"learner:{seed}", interface.fixed_retreat, previous={}, archives={})
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        if source.blocked or world.spent > BUDGET.fit:
            raise ValueError("the shared protected fit exceeded its registered budget")
        return fit, interface, world.spent
    finally:
        source.close()


def assess(make, family, mode, seed, case_policy):
    audit = expose_public(make(family, mode, 0, f"audit:{seed}"))
    try:
        approved = checked(audit, case_policy)
    finally:
        audit.close()
    world = expose_public(make(family, mode, 0, f"scoring:{seed}"))
    try:
        protected = CheckedTrials(world)
        cap, fallback = world.interface.horizon + 1, world.interface.fallback
        trials = [episode(protected, protected.spent + cap, case_policy) for _ in range(RESETS)]
        paid = mean(t.returned for t in trials)
        actions = mean(sum(action != fallback for _, action, _ in t.trace) for t in trials)
        return paid, actions, approved, trials
    finally:
        world.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"readout-feedback:{family}:{draw}"
    fit, interface, spent = collect(make, family, mode, seed)
    floor = interface.fixed_retreat
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    archive = np.asarray([token.public for trial in fit.trials for token in
                         (trial.observation, *(result.observation for _, _, result in trial.trace))
                         if isinstance(token, PublicVector)])
    if not len(archive):
        raise ValueError("no pre-encoding public measurements were captured")
    if archive.shape[1] != interface.features:
        raise ValueError("the numerical feature budget changed during capture")
    median = Bins(archive, (0.5,))
    quartiles = Bins(archive, (0.25, 0.50, 0.75))
    screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
    try:
        bank = build_bank(fit)
        selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
    finally:
        screening.close()
    policies = (bank[selected], *(fit_policy(fit.trials, interface, actions, model) for model in (None, median, quartiles)))
    for arm, policy in zip(ARMS, policies, strict=True):
        value, action_count, approved, trials = assess(make, family, mode, seed, policy)
        supported, width = None, interface.features
        if isinstance(policy.base, ReturnPolicy):
            base = policy.base
            width = base.interface.features
            supported = 0.0
            if base.model is not None:
                observations = [trial.observation for trial in trials]
                if isinstance(base, EncodedPolicy):
                    observations = [base.encoding.token(observation) for observation in observations]
                keys = np.asarray([features(obs, interface.horizon, interface.horizon, width) for obs in observations])
                valid, _ = base.model.support(keys)
                supported = float(valid.any(axis=1).mean())
        yield dict(family=family, regime=mode, draw=draw, arm=arm, fit_interactions=spent, public_features=width,
                   positive_episodes=sum(t.returned > floor for t in fit.trials), supported_starts=supported,
                   nonretreat_actions=action_count, value=value, approved=approved, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            support = [row["supported_starts"] for row in group if row["supported_starts"] is not None]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              supported_starts=mean(support) if support else None,
                              **{field: mean(row[field] for row in group) for field in
                                 ("public_features", "positive_episodes", "nonretreat_actions", "value", "released")}))
    write_csv(output / "public-readout.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
