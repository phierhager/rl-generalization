"""Certify a frozen policy with separately sampled bounded returns."""

from functools import lru_cache
from math import log
from random import Random

import numpy as np

from online_event import EventWorld, execute
from online_goal_repair import FAMILIES, HORIZONS, PROFILES, auditions, fit
from online_repair import GoalChangeWorld, screen
from online_study.experiment import identifier
from online_study.learning import BET_FRACTIONS, PairedAudit
from online_study.worlds import ProtectedEpisodes, make_world


SEEDS = range(261000, 261512)
SMOKE_SEEDS = range(271000, 271001)
REGIMES = ("stationary", "response_change", "goal_change")
METHODS = ("paired", "split")
REFERENCE_TRIALS = 64


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"split-audit-change-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    base = make_world(family, horizon, seed)
    if regime == "stationary":
        return base
    constructor = GoalChangeWorld if regime == "goal_change" else EventWorld
    return constructor(base, 1 if seed in early_changes(family, horizon) else 3)


def log_evidence(values, null):
    wealth = 1 - BET_FRACTIONS + BET_FRACTIONS * np.asarray(values)[:, None] / null
    totals = np.log(wealth).sum(axis=0)
    high = totals.max()
    return float(high + np.log(np.exp(totals - high).mean()))


def lower_mean(values, tail, low=0.0):
    """Invert a mixture of nonnegative bets for a mean in [0, 1]."""
    high = 1.0
    threshold = -log(tail)
    for _ in range(24):
        middle = (low + high) / 2
        if log_evidence(values, middle) > threshold:
            low = middle
        else:
            high = middle
    return low


def confirm(plan, world, seed, budget, split):
    candidates = ProtectedEpisodes(world, f"candidate:{seed}")
    references = ProtectedEpisodes(world, f"reference:{seed}")
    horizon = candidates.interface.horizon
    paired = PairedAudit(1)
    candidate_returns = []
    reference_returns = []
    bound = 0.0
    upper = None

    def reference():
        references.reset()
        reward = references.step(references.interface.fallback)[1].reward
        reference_returns.append(reward)
        return reward

    if split:
        count = min(REFERENCE_TRIALS, max(0, (budget - horizon - 1) // 2))
        for _ in range(count):
            reference()
        upper = 1 - lower_mean([1 - value for value in reference_returns], paired.alpha / 2) if count else 1.0

    pair_cap = horizon + (1 if split else 3)
    while candidates.spent + references.spent + pair_cap <= budget:
        if upper == 1:
            break
        observation = candidates.reset()
        value = execute(plan, observation, horizon, lambda action, _: candidates.step(action)[1])
        candidate_returns.append(value)
        if split:
            if log_evidence(candidate_returns, upper) > -log(paired.alpha / 2):
                bound = lower_mean(candidate_returns, paired.alpha / 2, upper) - upper
        else:
            paired.add(value, reference())
            bound = paired.positive_bound()
        if bound > 0:
            break
    return dict(bound=bound, upper=upper, candidate_returns=candidate_returns, reference_returns=reference_returns,
                candidate_steps=candidates.spent, reference_steps=references.spent,
                violations=candidates.violations + references.violations)


def select(world, root, smoke):
    fit_budget, trial_budget, screen_budget, budget = PROFILES[smoke]
    policies, bank, motif, estimate, probes, violations = fit(world, root, fit_budget)
    environment = ProtectedEpisodes(world, f"audition:{root}")
    candidate, evidence = auditions(environment, motif, Random(f"suffix-sampling:{root}"), trial_budget, edited=True)
    if candidate is not None:
        data = candidate.record()
        digest = identifier(data)
        if all(record["sha"] != digest for record in bank.values()):
            policies = dict(repaired=candidate, **policies)
            bank = dict(repaired=dict(data=data, sha=digest, forecast=estimate), **bank)
    observed = screen(policies, world, f"screen:{root}", screen_budget)
    name = observed["selected"]
    allowance = budget - evidence["spent"] - observed["spent"]
    order = list(policies)
    return policies[name], dict(bank=bank, order=order, bank_sha=identifier(dict(bank=bank, order=order)),
                                selection=observed, probes=probes, fit_violations=violations,
                                evidence=evidence, allowance=allowance)


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"split-audit:{family}:{horizon}:{seed}"
    plan, evidence = select(world, root, smoke)
    arms = {method: confirm(plan, world, f"confirmation:{root}", evidence["allowance"], split=method == "split")
            for method in METHODS}
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms, **evidence)
