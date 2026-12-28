"""Identify decisions from paired delayed reads and protected terminal thresholds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from math import comb
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_joint_reply_external as design
from wide_transfer import randomized_return_rules_study as protected
from wide_transfer import spaced_reply_probe_development as discovery


TAG, FIT_BUDGET = 'spaced_reply_threshold_goal', protected.FIT_BUDGET
LAWS = ('stationary', 'objective', 'dynamics', 'observation', 'actions', 'aliased', 'misdirected')
PROBABILITY_CORRECT = .98


@cache
def tables():
    coordinates = np.asarray(tuple(product(range(3), repeat=2)))
    fields = np.asarray(tuple(product(range(3), repeat=3)))
    choices = (fields[:, :2] @ coordinates.T + fields[:, 2, None]) % 3
    pairs = tuple(product(range(len(fields)), repeat=2))
    return choices[np.asarray(pairs)]


def binomial(count, probability):
    return np.asarray([comb(count, k) * probability**k * (1 - probability)**(count - k)
                       for k in range(count + 1)])


@cache
def probabilities(cycles):
    """Predict a positive report for each match count and possible terminal threshold."""
    result = np.zeros((cycles + 1, cycles + 1, cycles))
    for later in range(cycles + 1):
        unknown = binomial(later, 1 / 3)
        for matched in range(cycles - later + 1):
            matched_success = binomial(matched, PROBABILITY_CORRECT)
            mismatched = cycles - later - matched
            unmatched_success = binomial(mismatched, (1 - PROBABILITY_CORRECT) / 2)
            distribution = np.convolve(np.convolve(unknown, matched_success), unmatched_success)
            result[later, matched] = distribution[:0:-1].cumsum()[::-1]
    return result


class ThresholdQueries:
    def __init__(self, cycles, seed, adaptive):
        self.policies, self.likelihood = tables(), probabilities(cycles)
        self.weights = np.full((len(self.policies), cycles), 1 / (len(self.policies) * cycles))
        self.cycles, self.rng, self.adaptive = cycles, Random(seed), adaptive

    def begin(self):
        self.matches = np.zeros(len(self.policies), dtype=int)
        self.visited = 0

    def choose(self, cue, word):
        possible = self.policies[:, cue, word]
        if self.adaptive:
            left = self.cycles - self.visited - 1
            evidence = self.likelihood[left]
            positive = np.asarray([np.sum(self.weights * evidence[self.matches + (possible == action)])
                                   for action in range(3)])
            difference = np.abs(positive - .5)
            action = self.rng.choice(np.flatnonzero(np.isclose(difference, difference.min())))
        else:
            action = self.rng.randrange(3)
        self.matches += possible == action
        self.visited += 1
        return int(action)

    def observe(self, positive):
        likelihood = self.likelihood[0, self.matches]
        self.weights *= likelihood if positive else 1 - likelihood
        self.weights /= self.weights.sum()

    def result(self):
        posterior = self.weights.sum(axis=1)
        best = posterior.argmax()
        return self.policies[best], float(posterior[best])


class Commitment(discovery.AssignedProbe):
    def __init__(self, reference, layout, cycles, choose, *, measured=True):
        super().__init__(reference, layout.period)
        self.layout, self.cycles, self.choose, self.evidence = layout, cycles, choose, measured
        self.schedule = (dict(layout.pulses),) * cycles
        self.slot = {phase: column for column, window in enumerate(layout.windows) for phase in window}
        self.rank = tuple({symbol: index for index, symbol in enumerate(labels)} for labels in layout.alphabets)
        self.cue = dict(zip(layout.observed[layout.cue], range(2), strict=True))

    def start(self, observation):
        self.visited = 0
        initial = self.reading(observation)
        return super().start(observation), (None, None), None, initial in self.layout.observed[0]

    def advance(self, state, action, observation):
        base, values, command, valid = state
        base = super().advance(base, action, observation)
        cycle, phase = divmod(base[0], self.period)
        if cycle >= self.cycles or not valid:
            return base, values, None, valid
        reading = self.reading(observation)
        if reading not in self.layout.observed[phase]:
            slot = self.slot.get(phase)
            if slot is None or values[slot] is not None or reading not in self.rank[slot]:
                return base, values, None, False
            values = tuple(self.rank[slot][reading] if index == slot else prior for index, prior in enumerate(values))
        if phase == 0:
            values, command = (None, None), None
        if phase == self.layout.cue:
            if None in values:
                return base, values, None, False
            pick = self.choose(self.cue[reading], values[0] * 3 + values[1])
            command = self.layout.commands[pick]
            self.visited += 1
        return base, values, command, True

    def action(self, state, remaining, abort=False):
        base, _, command, valid = state
        if abort or not valid:
            return self.reference.action(base[1], remaining, abort)
        return command if command is not None else super().action(base, remaining)


def fit(trials, reference, layout, cycles, seed, adaptive):
    if (layout is None or tuple(map(len, layout.alphabets)) != (3, 3)
            or len(layout.commands) != 3 or len(layout.observed[layout.cue]) != 2):
        return (), dict(goal='unsupported_commitment_roles', queries=0)
    model = ThresholdQueries(cycles, seed, adaptive)
    policy = Commitment(reference, layout, cycles, model.choose)
    actor = discovery.replies.DeadlineController(policy)
    positive, queries, incomplete, map_weight = 0, 0, 0, 0.
    while trials.available():
        model.begin()
        episode = trials.sample(actor, 'spaced_reply_terminal_query')
        if episode is None:
            break
        if policy.visited != cycles:
            incomplete += 1
            continue
        label = episode[1] > trials.floor
        positive += label
        queries += 1
        model.observe(label)
        table, map_weight = model.result()
        if positive >= 2 and map_weight >= .95:
            break
    active = trials.clean and positive >= 2 and map_weight >= .95
    rules = (((TAG, 'reply_threshold', (layout, cycles, tuple(tuple(map(int, row)) for row in table))), ()),) if active else ()
    status = 'candidate' if active else 'unresolved_goal'
    return rules, dict(goal=status, queries=queries, positive_queries=positive, incomplete=incomplete, map_weight=map_weight)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _, (layout, cycles, table)), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a spaced reply goal policy')
    actor = Commitment(reference, layout, cycles, lambda request, reply: table[request][reply], measured=evidence)
    return discovery.replies.DeadlineController(actor)


def compare(identity):
    law, draw = identity
    family, seed = discovery.LATENT, f'disclosed-spaced-reply-goal:{draw}'
    output = []
    for adaptive in (False, True):
        world = design.Episodes(family, law, 0, f'{seed}:fit')
        try:
            capability, reference = world.pressure_capability(), design.reference(world)
            trials = discovery.replies.evidence.Trials(world, capability, FIT_BUDGET, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                layout, result = discovery.investigate(trials, reference, capability, f'{seed}:spaced')
                source_charge = world.spent
                cycles = world.interface.horizon // layout.period if layout else 0
                rules, goals = fit(trials, reference, layout, cycles, f'{seed}:queries', adaptive)
            charge = world.spent
            if charge != sum(receipt[2] for receipt in trials.receipts) or charge > FIT_BUDGET:
                raise ValueError('account for every structural and objective probe')
        finally:
            world.close()
        sentinel, sentinel_charge, records = None, 0, ()
        if rules:
            with patch.object(protected, 'design', design):
                sentinel, sentinel_charge, records = protected.sentinel(family, law, seed, charge)
        with patch.object(protected.audit, 'restore', restore):
            attained = protected.audit.admit_and_assess(design, family, law, seed, rules if sentinel is None else (),
                                                         charge + sentinel_charge)
        score = attained.pop('audit')
        attained.pop('mode')
        output.append(dict(law=law, draw=draw, arm='adaptive' if adaptive else 'uniform',
                           structure=result['status'], structure_charge=source_charge, fitting_charge=charge-source_charge,
                           sentinel=sentinel, sentinel_losses=sum(value < attained['floor'] for _, value, _, _ in records),
                           admission=score['status'], **goals, **attained))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])
