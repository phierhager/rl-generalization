"""Test whether rare public event identities support decisions long after observation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_panel as design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import DEPTH, REFERENCE_RESETS
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1842600, 1842612)
ARMS = ('public_reading', 'recent_event', 'persistent_event')


def discover_events(histories):
    """Group rare recurrent tokens that appear in the same reference episodes in both folds."""
    support = [defaultdict(set), defaultdict(set)]
    frequency = [Counter(), Counter()]
    length = [0, 0]
    for number, history in enumerate(histories):
        fold = number % 2
        frequency[fold].update(history)
        length[fold] += len(history)
        for token in set(history):
            support[fold][token].add(number)
    half = len(histories) // 2
    reliable = [token for token in support[0] if all(
        .25 * half <= len(group[token]) <= .75 * half and counts[token] <= .20 * total
        for group, counts, total in zip(support, frequency, length, strict=True))]
    groups = []
    for token in sorted(reliable, key=lambda item: (-min(len(fold[item]) for fold in support), item)):
        for group in groups:
            if all(len(fold[token] & fold[other]) >= .75 * len(fold[token] | fold[other])
                   for other in group for fold in support):
                group.append(token)
                break
        else:
            groups.append([token])
    return {token: tag for tag, tokens in enumerate(groups, 1) for token in tokens}


def reference_histories(world, reference):
    checked = CheckedTrials(world)
    histories = []
    for _ in range(REFERENCE_RESETS):
        trial = protected_trial(checked, reference, world.baseline, checked.spent + world.interface.horizon + 1)
        readings = (trial.observation, *(result.observation for _, _, result in trial.trace[:-1]))
        histories.append(tuple(token for token, _ in readings))
        if world.raw != world.baseline:
            raise ValueError('event discovery must use the protected reference')
    return histories


class PublicReference:
    def __init__(self, original):
        self.original = original
        self.representation = self
        self.fallback, self.guards, self.table = original.fallback, original.guards, original.table

    def start(self, observation):
        return self.original.representation.start(observation[0])

    def advance(self, context, command, observation):
        return self.original.representation.advance(context, command, observation[0])

    def action(self, context, remaining, abort=False):
        return self.original.action(context, remaining, abort)


class Episodes(design.Episodes):
    def configure(self, events, duration):
        self.events, self.duration = events, duration

    def project(self, observation):
        event = self.events.get(observation)
        if event is not None:
            self.last_event, self.elapsed = event, 0
        elif self.elapsed is not None:
            self.elapsed += 1
        current = self.last_event if self.duration is None or self.elapsed is None or self.elapsed <= self.duration else 0
        return observation, current

    def reset(self):
        self.last_event, self.elapsed = 0, None
        return self.project(super().reset())

    def step(self, command):
        action, result = super().step(command)
        return action, result._replace(observation=self.project(result.observation))


class DevelopmentPanel:
    ceiling = staticmethod(design.ceiling)

    def __init__(self, arm):
        self.arm, self.events = arm, {}

    def Episodes(self, family, law, switch, seed):
        if seed.startswith('budgeted-option:fit:'):
            world = Episodes(family, law, switch, seed)
            world.configure({}, None)
            reference = DeadlineController(self.reference(world))
            self.events = self.discover(world, reference)
        else:
            world = Episodes(family, law, switch, seed)
        active = self.events if self.arm != ARMS[0] else {}
        duration = DEPTH if self.arm == ARMS[1] else None
        world.configure(active, duration)
        return world

    @staticmethod
    def reference(world):
        return PublicReference(design.reference(world))

    def discover(self, world, reference):
        return discover_events(reference_histories(world, reference))


def case(identity):
    for arm in ARMS:
        panel = DevelopmentPanel(arm)
        row = assess(identity, panel=panel)
        yield dict(arm=arm, event_classes=len(set(panel.events.values())), event_tokens=len(panel.events), **row)


def materialize(identity):
    return list(case(identity))


def report(output, workers):
    tasks = [(family, law, draw) for family, spec in design.FAMILIES.items() if spec.qualified
             for law, draw in product(design.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(materialize, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
