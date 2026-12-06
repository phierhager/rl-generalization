"""Check the response frequencies of an issued policy and propose fresh action mappings."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean

import numpy as np

from online_study.learning import PairedAudit
from wide_transfer.core import episode
from wide_transfer.directional_monitor_development import SequentialRanks
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_controller import ResponsePolicy
from wide_transfer.stochastic_effects import ResponseSet, lower_event


CALIBRATION = 32
RESPONSE_THRESHOLD = 40
REMAP_ROUNDS = 16


def response_loss(trial, models):
    previous, mismatches = trial.observation, []
    for _, action, result in trial.trace:
        prior, following = view(previous), view(result.observation)
        previous = result.observation
        if action in models and prior is not None and following is not None:
            forecast, valid = models[action].predict(prior.ravel())
            mismatches.append(not valid or not np.array_equal(forecast, following.ravel()))
    return mean(mismatches) if mismatches else 0.0


class ResponseMonitor:
    def __init__(self, models, calibration, seed):
        self.models = models
        self.wealth = SequentialRanks(seed, calibration)

    def alarm(self, trial):
        return self.wealth.observe(response_loss(trial, self.models)) >= RESPONSE_THRESHOLD


def initialize(checked, policy, limit, seed):
    models = policy.base.search.models
    cap = checked.interface.horizon + 1
    costs = []
    for _ in range(CALIBRATION):
        if checked.spent + cap > limit:
            break
        trial = episode(checked, limit, policy)
        if trial.alarm:
            return None, trial.alarm
        costs.append(response_loss(trial, models))
    return (ResponseMonitor(models, costs, seed) if len(costs) >= 8 else None), None


def fresh_responses(checked, actions, shape, end, seed):
    interface = checked.interface
    rng = Random(seed)
    rows = [defaultdict(list), defaultdict(list)]
    for cycle in range(REMAP_ROUNDS):
        order = list(actions)
        rng.shuffle(order)
        for action in order:
            prefix = rng.choices(actions, k=min(interface.horizon - 2, rng.randint(1, 3))) if cycle % 2 else []
            if checked.spent + len(prefix) + 3 > end:
                return rows
            probe = ContextPulse((*prefix, action), interface.horizon, interface.fallback)
            trial = episode(checked, end, probe)
            position = len(prefix)
            if position >= len(trial.trace):
                continue
            prior = trial.trace[position - 1][2].observation if position else trial.observation
            before, after = view(prior), view(trial.trace[position][2].observation)
            if before is not None and after is not None and before.shape == after.shape == shape:
                rows[cycle % 2][action].append((before.ravel(), after.ravel()))
    return rows


def validated_mappings(rows, basis, actions):
    mappings = {}
    tail = .05 / (2 * len(actions) * len(basis))
    for command in actions:
        if min(len(part[command]) for part in rows) < 3:
            continue
        rankings = []
        for fold in rows:
            observations = fold[command]
            before, after = (np.asarray(column) for column in zip(*observations, strict=True))
            counts = Counter()
            for name, effect in basis.items():
                prediction, known = effect.predict(before)
                counts[name] = int((known & (prediction == after).all(axis=1)).sum())
            rankings.append(counts.most_common(2))
        sizes = [len(fold[command]) for fold in rows]
        if any(fold[0][1] < .60 * n or len(fold) > 1 and fold[0][1] == fold[1][1]
               for fold, n in zip(rankings, sizes, strict=True)):
            continue
        source = rankings[0][0][0]
        if source == rankings[1][0][0]:
            nominal = min(lower_event(r[0][1], n, tail) for r, n in zip(rankings, sizes, strict=True))
            mappings[command] = ResponseSet(basis[source], tuple(effect for name, effect in basis.items() if name != source),
                                            nominal, 0.0)
    return mappings


def recollect(checked, incumbent, limit, seed):
    source = incumbent.base.search
    interface = checked.interface
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    basis = {action: effect.nominal if isinstance(effect, ResponseSet) else effect for action, effect in source.models.items()}
    if not actions or not basis:
        return None
    reserve = max(512, 4 * (interface.horizon + 1) + 8)
    rows = fresh_responses(checked, actions, source.shape, limit - reserve, seed)
    updated = validated_mappings(rows, basis, actions)
    if updated:
        search = StructuredSearch(updated, source.shape, source.goals)
        return DeadlineController(ResponsePolicy(search, interface.horizon, interface.fallback, interface.fixed_retreat))
    return None


def paired_repair(checked, proposed, incumbent, limit, attempt):
    proof = PairedAudit(attempt)
    floor = checked.interface.fixed_retreat
    cap = 2 * (checked.interface.horizon + 1)
    while checked.spent + cap <= limit:
        prior = episode(checked, limit, incumbent)
        current = episode(checked, limit, proposed)
        if current.alarm:
            break
        proof.add((current.returned - floor) / (1 - floor), (prior.returned - floor) / (1 - floor))
        if proof.positive_bound() > 0:
            return True
    return False
