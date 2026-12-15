"""Find recurring commitment landmarks and test whether a sensing interval recovers useful reports."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import asynchronous_signal_development as source
from wide_transfer import coherent_event_transfer_external as design


evidence, protected = source.evidence, source.protected
FAMILY = design.tasks.RECEIVER
TAG = 'recurring_checked_cadence'
PASSIVE, SURVEY, FIT, CHECK = 10, 6, 6, 5
CADENCES = 1, 2, 3


@dataclass(frozen=True)
class Frame:
    start: int
    request: int
    passive: frozenset
    drive: int
    cadence: int
    labels: tuple = ()


def boundaries(paths):
    passive = frozenset(map(int, paths.ravel()))
    isolated = []
    for token in sorted(passive):
        if all(sum(word == token and (index == 0 or row[index - 1] != token) and
                   (index + 1 == len(row) or row[index + 1] != token) for index, word in enumerate(row)) >= 3
               for row in paths):
            isolated.append(token)
    candidates = []
    for start, request in permutations(isolated, 2):
        filtered = [[int(word) for word in row if word in (start, request)] for row in paths]
        if all(len(items) >= 6 and items == [start, request] * (len(items) // 2) for items in filtered):
            candidates.append((start, request))
    return (*candidates[0], passive) if len(candidates) == 1 else None


def reports(path, frame):
    windows, current = [], None
    for word in path:
        if word == frame.start:
            current = []
        elif current is not None:
            if word == frame.request:
                windows.append(current)
                current = None
            elif word not in frame.passive:
                current.append(int(word))
    return windows


def support(paths, frame):
    folds = [[group for path in paths[offset::2] for group in reports(path, frame)] for offset in range(2)]
    labels = [tuple(sorted({word for group in fold for word in group})) for fold in folds]
    if len(labels[0]) != 3 or labels[0] != labels[1] or any(not fold for fold in folds):
        return (), 0.
    strength = min(mean(Counter(group).most_common(1)[0][1] if group else 0 for group in fold) for fold in folds)
    return labels[0], strength


class Cadence(evidence.TimedProbe):
    def __init__(self, reference, frame, table=(), *, measured=True):
        super().__init__(reference, (), None, evidence=measured)
        self.pattern = frame
        self.table = dict(zip(frame.labels, table))

    def start(self, observation):
        word = self.reading(observation)
        return super().start(observation), word, 0 if word == self.pattern.start else None, ()

    def advance(self, state, action, observation):
        reference, previous, offset, observed = state
        reference = super().advance(reference, action, observation)
        word = self.reading(observation)
        if word == self.pattern.start:
            return reference, word, 0, ()
        if previous == self.pattern.request or offset is None:
            return reference, word, None, ()
        if word in self.table:
            observed = (*observed, word)
        return reference, word, offset + 1, observed

    def action(self, state, remaining, abort=False):
        reference, word, offset, observed = state
        if not abort and offset is not None:
            if word == self.pattern.request:
                if observed:
                    label, count = Counter(observed).most_common(1)[0]
                    if count >= source.STABILITY * len(observed):
                        return self.table[label]
            elif offset % self.pattern.cadence == 0:
                return self.pattern.drive
        return self.reference.action(reference[1], remaining, abort)


def survey(trials, reference, capability, passive=None):
    if passive is None:
        passive = evidence.gather(trials, reference, PASSIVE, 'cadence_reference')
    limits = boundaries(passive[0]) if passive is not None else None
    if limits is None:
        return {}, ()
    commands = tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return {}, commands
    candidates = {}
    for drive, stride in product(commands, CADENCES):
        frame = Frame(*limits, drive, stride)
        test = evidence.gather(trials, Cadence(reference, frame), SURVEY, 'cadence_sensor_check')
        if test is None:
            return {}, commands
        labels, strength = support(test[0], frame)
        if labels and strength >= 1.:
            candidates[replace(frame, labels=labels)] = strength
    return candidates, commands


def choose(trials, reference, frame, commands, seed, *, fit=FIT, check=CHECK, minimum=0.):
    if frame is None or trials.available() < 6 * fit + 2 * check:
        return ()
    tables = tuple(permutations(commands))
    actors = [evidence.DeadlineController(Cadence(reference, frame, table)) for table in tables]
    order = list(range(len(tables))) * fit
    stream = Random(seed)
    stream.shuffle(order)
    values = [[] for _ in tables]
    for index in order:
        result = trials.sample(actors[index], 'cadence_terminal_map')
        if result is None:
            return ()
        values[index].append(result[1])
    finalists = sorted(range(len(tables)), key=lambda index: mean(values[index]), reverse=True)[:2]
    screening = []
    for index in finalists:
        checks = trials.gather(actors[index], check, 'cadence_terminal_selection')
        if len(checks) != check:
            return ()
        screening.append((mean(value for _, value in checks), index))
    value, winner = max(screening)
    if value <= trials.floor + minimum:
        return ()
    return rules_for(frame, tables[winner])


def rules_for(frame, table):
    state = frame.start, frame.request, tuple(sorted(frame.passive)), frame.drive, frame.cadence, frame.labels
    return (((TAG, frame.cadence, (state, table)), ()),)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _, (state, table)), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a checked recurring cadence')
    return source.evidence.DeadlineController(Cadence(reference, Frame(*state), table, measured=evidence))


def compare(identity):
    law, draw = identity
    seed = f'disclosed-recurring-cadence:{draw}'
    rows = []
    for arm in ('continuous_sensing', 'validated_interval'):
        world = design.Episodes(FAMILY, law, 0, f'{seed}:fit')
        try:
            capability, reference = world.pressure_capability(), design.reference(world)
            trials = source.Trials(world, capability, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                surveyed, commands = survey(trials, reference, capability)
                eligible = [frame for frame in surveyed if arm == 'validated_interval' or frame.cadence == 1]
                winner = max(eligible, key=surveyed.get) if eligible else None
                rules = choose(trials, reference, winner, commands, seed)
            spent = world.spent
            if spent != sum(row[2] for row in trials.receipts):
                raise ValueError('every charged cadence trial needs a verified fitting receipt')
        finally:
            world.close()
        pressure, charge = None, 0
        if rules:
            with patch.object(protected, 'design', design):
                pressure, charge, _ = protected.sentinel(FAMILY, law, seed, spent)
        with patch.object(protected.audit, 'restore', restore):
            result = protected.audit.admit_and_assess(design, FAMILY, law, seed, rules if pressure is None else (), spent + charge)
        audit = result.pop('audit')
        result.pop('mode')
        rows.append(dict(law=law, draw=draw, arm=arm, cadence=winner.cadence if winner else None,
                         acquisition=bool(winner), nominated=bool(rules), pressure=pressure, source_charge=spent,
                         admission=audit['status'], **result))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(design.regimes(FAMILY), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])
