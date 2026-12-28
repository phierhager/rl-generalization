"""Check whether screened action paths supply missing recurrent policy contexts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain, islice, product, zip_longest
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import CONTEXT_LIMIT, DEPTH, signatures
from wide_transfer.recurrent_residual_development import FITTING_BUDGET, PANELS, propose_with_edits
from wide_transfer.trajectory_screen_development import follows


DRAWS = range(1842840, 1842848)
ARMS = ('reference_contexts', 'reached_contexts', 'reached_more_rules')


def reached_contexts(reference_keys, incumbent, evidence, floor):
    """Use successful matching paths for feature discovery before any independent outcome audit."""
    support = Counter()
    for trial, payout in evidence:
        if payout <= floor or not follows(incumbent, trial):
            continue
        current, previous, seen = trial.observation[0], (), set()
        for remaining, _command, outcome in trial.trace:
            if remaining > 1:
                seen.update(signatures(current, previous))
            previous, current = (*previous, current)[-DEPTH:], outcome.observation[0]
        support.update(seen)
    known = set(reference_keys)
    by_observation = defaultdict(list)
    for feature in sorted(support, key=lambda key: (-support[key], key)):
        if support[feature] >= 4 and feature not in known:
            by_observation[feature[1]].append(feature)
    new = (feature for rank in range(max(map(len, by_observation.values()), default=0))
           for features in by_observation.values() for feature in features[rank:rank+1])
    combined = chain.from_iterable(zip_longest(reference_keys, new))
    return tuple(islice((value for value in combined if value is not None), CONTEXT_LIMIT))


def case(task):
    index, family, law, draw = task
    variants = (partial(propose_with_edits, incumbent=True),
                partial(propose_with_edits, incumbent=True, context_selector=reached_contexts),
                partial(propose_with_edits, incumbent=True, context_selector=reached_contexts, rule_limit=12))
    identity = family, law, draw
    return [dict(arm=arm, **assess(identity, build=build, fit_limit=FITTING_BUDGET, panel=PANELS[index]))
            for arm, build in zip(ARMS, variants, strict=True)]


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
