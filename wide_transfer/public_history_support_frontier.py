"""Measure candidate gains and unsupported actions on their own public histories."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import event_age_memory_development as event


NAMESPACE = 'disclosed-public-history-support-frontier'
FULL, CURRENT, PREVIOUS, DISTINCT = ARMS = 'vocabulary', 'current', 'previous', 'distinct_history'
LEVELS = CURRENT, PREVIOUS, DISTINCT
MIN_RESETS = 2
panel, history, model = event.panel, event.history, event.model


def update(state, word):
    if state is None:
        return word, None, None, None
    current, _, latest, earlier = state
    return (word, current, latest, earlier) if word == current else (word, current, current, latest)


def keys(state, command):
    current, previous, latest, earlier = state
    return (current, command), (current, previous, command), (current, latest, earlier, command)


def support(episodes):
    counts = [Counter() for _ in LEVELS]
    for observations, actions, _ in episodes:
        traces, state = [set() for _ in LEVELS], None
        for word, action in zip(observations[:len(actions)], actions, strict=True):
            state = update(state, word)
            for seen, key in zip(traces, keys(state, action), strict=True):
                seen.add(key)
        for numbered, touched in zip(counts, traces, strict=True):
            numbered.update(touched)
    return counts


class SupportedPolicy:
    guards, table = {}, {}

    def __init__(self, candidate, reference, counts, level):
        self.representation, self.fallback = self, candidate.fallback
        self.candidate, self.reference, self.counts, self.level = candidate, reference, counts, level

    def start(self, observation):
        return (self.candidate.representation.start(observation), self.reference.representation.start(observation),
                update(None, model.unwrap(observation)))

    def advance(self, context, action, observation):
        candidate, baseline, state = context
        return (self.candidate.representation.advance(candidate, action, observation),
                self.reference.representation.advance(baseline, action, observation),
                update(state, model.unwrap(observation)))

    def action(self, context, remaining, abort=False):
        candidate, baseline, state = context
        if abort:
            return self.fallback
        reference = self.reference.action(baseline, remaining)
        if candidate[0][0] == self.candidate.representation.readings.unknown:
            return reference
        desired = self.candidate.action(candidate, remaining)
        if self.level is not None and self.counts[self.level][keys(state, desired)[self.level]] < MIN_RESETS:
            return reference
        return desired


def displacement(trials, policy, horizon, counts):
    steps = changed = 0
    outside = [0] * len(LEVELS)
    thin = [0] * len(LEVELS)
    for observed, pressed, _ in trials:
        state = policy.start(observed[0])
        for age, (action, after) in enumerate(zip(pressed, observed[1:], strict=True)):
            remaining = horizon-age
            _, baseline, public = state
            planned = policy.action(state, remaining) if remaining > 1 else policy.fallback
            if action != planned:
                raise ValueError('a recorded command must match the complete assessed policy')
            if action != policy.reference.action(baseline, remaining) and action != policy.fallback:
                changed += 1
                for index, (counts_at_level, key) in enumerate(zip(counts, keys(public, action), strict=True)):
                    number = counts_at_level[key]
                    outside[index] += number == 0
                    thin[index] += number < MIN_RESETS
            steps += 1
            state = policy.advance(state, action, after)
    return dict(displacement=changed / steps, actions=steps,
                **{f'outside_{level}': n / steps for level, n in zip(LEVELS, outside, strict=True)},
                **{f'thin_{level}': n / steps for level, n in zip(LEVELS, thin, strict=True)})


def evaluate(identity):
    family, law, draw = identity
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    seed, data, commands, charge = history.collection(identity, NAMESPACE, design=panel)
    features, weights, _ = history.fit_terminal(data, commands, horizon, history.STREAM, representation=event.EventAges)
    counts = support(data)
    rows = []
    for level, arm in zip((None, 0, 1, 2), ARMS, strict=True):
        used = []

        def make(_, fallback):
            candidate = event.ExpandedAgeActor(features, weights, commands, fallback)
            policy = SupportedPolicy(candidate, event.continuation.reference(task), counts, level)
            used.append(policy)
            return policy

        trials, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS, make)
        if scope or len(used) != 1 or len(trials) != model.ASSESS:
            raise ValueError('require one fixed protected policy and all of its independent assessments')
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, gain=mean(value for _, _, value in trials),
                         fitting_charge=charge, assessment_charge=spent, **displacement(trials, used[0], horizon, counts)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panel.authenticate_learner()
    roster = ((family, law, draw) for family, nominated in panel.NOMINATIONS.items()
              for law in ('stationary', nominated) for draw in range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
