"""Measure the value of contextual trajectory reuse given a disclosed decision boundary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_joint_reply_external as design
from wide_transfer import public_joint_reply_development as trajectories
from wide_transfer import randomized_return_rules_study as protected


FAMILIES = design.tasks.NATIVE, design.tasks.FLOW
TAG = 'checked_preview_trajectory'
ARMS = 'ordered_prefix', 'prefix_multiset'


def context(words, canonical):
    return (words[0], tuple(sorted(words[1:-1])), words[-1]) if canonical else words


class Preview(trajectories.TimedProbe):
    def __init__(self, reference, boundary, *, commands=(), seed=None, bank=None, canonical=False, measured=True):
        super().__init__(reference, commands, seed, evidence=measured)
        self.boundary, self.bank, self.canonical = boundary, bank, canonical

    def start(self, observation):
        reading = self.reading(observation)
        return super().start(observation), (reading,), None, reading

    def advance(self, snapshot, action, observation):
        base, prefix, planned, _ = snapshot
        base = super().advance(base, action, observation)
        age, reading = base[0], self.reading(observation)
        if age <= self.boundary:
            prefix += (reading,)
        if self.bank is not None:
            if age == self.boundary:
                planned = self.bank.get(context(prefix, self.canonical))
            if planned is not None:
                step = age - self.boundary
                if step >= len(planned) or reading != planned[step][0]:
                    planned = None
        return base, prefix, planned, reading

    def action(self, snapshot, remaining, abort=False):
        base, _, planned, _ = snapshot
        age = base[0]
        if abort or age < self.boundary:
            return self.reference.action(base[1], remaining, abort)
        if self.bank is None:
            return self.random.choice(self.commands)
        return planned[age-self.boundary][1] if planned else self.reference.action(base[1], remaining)


def enroll(samples, boundary, floor, canonical):
    best, visited, positive = {}, set(), set()
    for trial, raw in samples:
        words, choices = trajectories.path(trial)
        if len(choices) <= boundary:
            continue
        key = context(words[:boundary+1], canonical)
        visited.add(key)
        if raw <= floor:
            continue
        positive.add(key)
        if key not in best or best[key][0] < raw:
            best[key] = raw, tuple(zip(words[boundary:len(choices)], choices[boundary:], strict=True))
    bank = {key: record[1] for key, record in best.items()}
    return bank, dict(visited=len(visited), positive_contexts=len(positive),
                      best_observed=max((record[0] for record in best.values()), default=floor))


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, canonical, (boundary, bank)), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a checked preview trajectory bank')
    actor = Preview(reference, boundary, bank=bank, canonical=canonical, measured=evidence)
    return trajectories.DeadlineController(actor)


def case(identity):
    family, law, draw = identity
    seed, boundary = f'disclosed-preview-replay:{family}:{draw}', design.TASKS[family].FIRST
    world = design.Episodes(family, law, 0, f'{seed}:learn')
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        trials = trajectories.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        actor = trajectories.DeadlineController(Preview(reference, boundary, commands=commands, seed=seed))
        with patch.object(world, 'discovery_scope', True):
            samples = trials.gather(actor, trials.available(), 'preview_replay_source')
        spent, floor = world.spent, world.baseline
        if sum(receipt[2] for receipt in trials.receipts) != spent:
            raise ValueError('account for every exploratory assignment')
    finally:
        world.close()
    result = []
    for arm in ARMS:
        canonical = arm == 'prefix_multiset'
        bank, details = enroll(samples, boundary, floor, canonical)
        rules = (((TAG, canonical, (boundary, bank)), ()),) if bank and trials.clean else ()
        sentinel, charge = None, 0
        if rules:
            with patch.object(protected, 'design', design):
                sentinel, charge, _ = protected.sentinel(family, law, seed, spent)
        with patch.object(protected.audit, 'restore', restore):
            scores = protected.audit.admit_and_assess(design, family, law, seed, rules if sentinel is None else (), spent+charge)
        audit = scores.pop('audit')
        scores.pop('mode')
        result.append(dict(family=family, law=law, draw=draw, arm=arm, trials=len(samples), training_interactions=spent,
                           sentinel=sentinel, admission=audit['status'], **details, **scores))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    args = cli.parse_args()
    cases = product(FAMILIES, ('stationary', 'objective', 'observation', 'actions'),
                    range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for records in pool.map(case, cases) for row in records])
