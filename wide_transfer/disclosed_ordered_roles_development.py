"""Discover recurring public event roles without requiring a fixed elapsed-time period."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as collection
from wide_transfer import live_inventory_scope_transfer_external as earlier
from wide_transfer import live_serial_readout_transfer_external as external


FOLD, MAX_ROLES = 12, 8
DRAWS, RESERVE = range(2326300, 2326308), 2326299
NAMESPACE = 'disclosed-ordered-role-cycles'
CASES = tuple((external.__name__, family, law) for family, edited in external.NOMINATIONS.items()
              for law in ('stationary', edited)) + (
    (external.__name__, external.tasks.NATIVE, 'aliased'),
    (earlier.__name__, earlier.tasks.NATIVE, 'actions'),
    (earlier.__name__, earlier.tasks.CORRELATION, 'observation'),
    (earlier.__name__, earlier.tasks.CASTING, 'objective'),
)
DESIGNS = {panel.__name__: panel for panel in (earlier, external)}


@dataclass(frozen=True)
class Roles:
    idle: int
    words: tuple[frozenset, ...]
    period: int | None

    def events(self, episode):
        return [(index, word) for index, word in enumerate(episode) if word != self.idle]


def elapsed_period(sequences, size):
    starts = [tuple(t for t, _ in events[::size]) for events in sequences]
    gaps = {right - left for clocks in starts for left, right in zip(clocks, clocks[1:])}
    if len(gaps) != 1 or len({clocks[0] for clocks in starts}) != 1:
        return None
    return next(iter(gaps))


def infer(episodes):
    idle, frequency = Counter(word for episode in episodes for word in episode).most_common(1)[0]
    if frequency < .4 * sum(map(len, episodes)):
        return None
    events = [[(index, word) for index, word in enumerate(episode) if word != idle] for episode in episodes]
    for count in range(2, MAX_ROLES + 1):
        if any(len(sequence) < 4 * count for sequence in events):
            break
        roles = tuple(frozenset(word for sequence in events for _, word in sequence[phase::count])
                      for phase in range(count))
        if len(set().union(*roles)) == sum(map(len, roles)):
            return Roles(idle, roles, elapsed_period(events, count))
    return None


def check(episodes, roles):
    lookup = {word: phase for phase, words in enumerate(roles.words) for word in words}
    events = [roles.events(episode) for episode in episodes]
    size = len(roles.words)
    known, wrong = 0, 0
    observations = sum(map(len, events))
    for sequence in events:
        for step, (_, word) in enumerate(sequence):
            if word in lookup:
                known += 1
                wrong += lookup[word] != step % size
    accepted = all(len(sequence) >= 4 * size for sequence in events) and known >= .95 * observations and wrong == 0
    timed = accepted and roles.period is not None and elapsed_period(events, size) == roles.period
    return dict(event_count=observations, unknown=observations - known, contradictions=wrong,
                passed=accepted, clock_passed=timed)


def delay(episode, idle, rng):
    words = []
    for word in episode:
        words.append(word)
        if word == idle:
            words.extend([idle] * rng.randrange(3))
    return tuple(words)


def exchange(episode, roles):
    words = list(episode)
    (left, _), (right, _), *_ = roles.events(episode)
    words[left], words[right] = words[right], words[left]
    return tuple(words)


def assess(identity):
    (panel, family, law), draw = identity
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    histories, _, spent, failed = collection.evidence.gather(
        DESIGNS[panel], family, law, seed, 3 * FOLD,
        lambda commands, fallback: collection.evidence.Uniform(commands, fallback, f'{seed}:uniform'))
    if failed or len(histories) != 3 * FOLD:
        raise ValueError('role discovery requires complete protected trajectories')
    words = [tuple(map(collection.unwrap, observed[:len(commands)])) for observed, commands, _ in histories]
    roles = infer(words[:FOLD])
    header = dict(family=family, law=law, draw=draw, resets=len(words), spent=spent, inferred=roles is not None)
    if roles is None:
        return [dict(header, test=mode, passed=False, clock_passed=False) for mode in ('matched', 'delays', 'exchange')]
    checked = check(words[FOLD:2 * FOLD], roles)
    header.update(roles=len(roles.words), vocabularies=tuple(map(len, roles.words)), inferred_period=roles.period,
                  verified=checked['passed'])
    final = words[2 * FOLD:]
    rng = Random(f'{seed}:delay')
    cases = {'matched': final, 'delays': [delay(path, roles.idle, rng) for path in final],
             'exchange': [exchange(path, roles) for path in final]}
    results = []
    for mode, episodes in cases.items():
        stage = check(episodes, roles)
        stage['passed'] &= checked['passed']
        stage['clock_passed'] &= checked['clock_passed']
        results.append(dict(header, test=mode, **stage))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pool.map(assess, product(CASES, (RESERVE,) if args.smoke else DRAWS))
        write_csv(args.output, [row for group in rows for row in group])
