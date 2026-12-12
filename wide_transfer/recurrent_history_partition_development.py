"""Test whether mutually exclusive histories support different actions at the same reading."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.recurrent_entry_development import compare
from wide_transfer.recurrent_subset_counterexample_development import screen
from wide_transfer.transport_learner import CheckedTrials


BLOCKS = 12
KEYS = 24
DRAWS = range(1840220, 1840226)


def diverse_observations(checked, world):
    counts = Counter()
    for _ in range(source.DISCOVERY):
        _, path = source.trial(checked, world)
        current, history, keys = path.observation, (), set()
        for remaining, _, outcome in path.trace:
            if remaining > 1:
                keys.update(source.features(current, history))
            current, history = outcome.observation, (*history, current)[-source.DEPTH:]
        counts.update(keys)
    by_signal = defaultdict(list)
    for key in sorted(counts, key=lambda feature: (-counts[feature], feature)):
        if counts[key] >= source.DISCOVERY / 5:
            by_signal[key[1]].append(key)
    for index in range(max((len(keys) for keys in by_signal.values()), default=0)):
        for keys in by_signal.values():
            if index < len(keys):
                yield keys[index]


def disjoint(key, other):
    if key[1] != other[1]:
        return True
    return key[0] > 0 and key[0] == other[0] and key[2] != other[2]


def choose(ranked, constraint):
    rules = []
    for _, key, command in ranked:
        if all(constraint(key, previous) for previous, _ in rules):
            rules.append((key, command))
        if len(rules) == source.OUTPUT_RULES:
            break
    return tuple(rules)


def fit(family, law, seed):
    world = source.tasks.Episodes(family, law, 0, f'history-partition-fit:{seed}')
    try:
        checked = CheckedTrials(world)
        keys = tuple(diverse_observations(checked, world))[:KEYS]
        measured = defaultdict(list)
        order = Random(f'history-partition-balanced:{seed}')
        for block in range(BLOCKS):
            jobs = list(product(keys, source.COMMANDS[1:]))
            order.shuffle(jobs)
            for key, command in jobs:
                raw, trajectory = source.trial(checked, world, ((key, command),))
                applied = sum(action == command for _, action, _ in trajectory.trace)
                measured[key, command, block % 2].append((raw, applied))
        ranked = []
        for key, command in product(keys, source.COMMANDS[1:]):
            samples = [measured[key, command, fold] for fold in (0, 1)]
            if any(sum(count > 0 for _, count in batch) < BLOCKS // 4
                   or min(raw for raw, _ in batch) < world.baseline for batch in samples):
                continue
            gain = min(mean(raw for raw, _ in batch) for batch in samples) - world.baseline
            if gain > .008:
                ranked.append((gain, key, command))
        ranked.sort(reverse=True)
        return (choose(ranked, lambda key, other: key[1] != other[1]), choose(ranked, disjoint),
                dict(fit_charge=checked.spent, probed_features=len(keys), positive_options=len(ranked)))
    finally:
        world.close()


def ambiguous(rules):
    return any(key[1] == other[1] and action != other_action
               for (key, action), (other, other_action) in product(rules, repeat=2))


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    single, split, fit_record = fit(family, law, seed)
    rows = []
    for name, rules in (('single_action_per_reading', single), ('disjoint_history_rules', split)):
        selected, diagnostics = screen(family, law, seed, rules, reuse=True)
        evidence = compare(family, law, seed, selected, source.Feedback, None)
        rows.append(dict(family=family, law=law, draw=draw, arm=name, changed=single != split,
                         selected_rules=len(selected), candidate_has_opposite_actions=ambiguous(rules),
                         retained_opposite_actions=ambiguous(selected), **diagnostics, **fit_record, **evidence))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    names = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    work = product(names, ('dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for group in pool.map(case, work) for row in group]
    write_csv(args.output, outcomes)
