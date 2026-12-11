"""Test staged recurrent fitting with common reference evidence and smaller data prefixes."""

import argparse
from collections import defaultdict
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


PREFIXES = (8, 12, 16, 24)
DRAWS = range(1840190, 1840196)


def candidate(keys, measured, blocks, baseline):
    ranked = []
    for key, command in product(keys, source.COMMANDS[1:]):
        samples = [measured[key, command][:blocks][fold::2] for fold in (0, 1)]
        if any(sum(count > 0 for _, count in batch) < blocks // 4
               or min(raw for raw, _ in batch) < baseline for batch in samples):
            continue
        score = min(mean(loss for loss, _ in batch) for batch in samples) - baseline
        if score > .008:
            ranked.append((score, key, command))
    chosen = []
    for _, key, command in sorted(ranked, reverse=True):
        if all(key[1] != present[1] for present, _ in chosen):
            chosen.append((key, command))
        if len(chosen) == source.OUTPUT_RULES:
            break
    return tuple(chosen), len(ranked)


def fit_prefixes(family, law, seed, prefixes=PREFIXES):
    world = source.tasks.Episodes(family, law, 0, f'pooled-reference-fit:{seed}')
    try:
        checked = CheckedTrials(world)
        keys = source.discover(checked, world)
        measured = defaultdict(list)
        order = Random(f'pooled-reference-balanced:{seed}')
        results = []
        for index in range(max(prefixes)):
            work = list(product(keys, source.COMMANDS[1:]))
            order.shuffle(work)
            for key, command in work:
                raw, trajectory = source.trial(checked, world, ((key, command),))
                used = sum(action == command for _, action, _ in trajectory.trace)
                measured[key, command].append((raw, used))
            if index + 1 in prefixes:
                rules, options = candidate(keys, measured, index + 1, world.baseline)
                results.append((index + 1, rules, dict(keys=len(keys), fit_options=options, fit_charge=checked.spent)))
        return results
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    original, evidence = source.learn(family, law, seed)
    comparisons = [('per_key_reference', original, dict(keys=evidence['keys'], fit_options=evidence['positive_options'],
                                                      fit_charge=evidence['fit_interactions']))]
    comparisons.extend((f'pooled_{size}', rules, fit) for size, rules, fit in fit_prefixes(family, law, seed))
    results = []
    for arm, rules, fit in comparisons:
        retained, diagnostics = screen(family, law, seed, rules, reuse=True)
        results.append(dict(family=family, law=law, draw=draw, arm=arm, selected_rules=len(retained), **fit, **diagnostics,
                            **compare(family, law, seed, retained, source.Feedback, None)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    names = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    work = list(product(names, ('dynamics', 'aliased', 'misdirected'), DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for group in pool.map(case, work) for row in group]
    write_csv(args.output, outcomes)
