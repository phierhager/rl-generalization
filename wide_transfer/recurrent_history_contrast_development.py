"""Find history features associated with changes in the value of randomized commands."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import DEPTH, signatures
from wide_transfer.recurrent_reached_factorial_development import FIT_BUDGET, MIN_EFFECT, MIN_REPEATS, PANELS, RULE_LIMITS, fit


DRAWS = range(1843280, 1843288)
ARMS = 'reading_effect', 'history_contrast'


def first_history(trial):
    """Record public history before the first time each randomized command can be used."""
    reading, recent = trial.observation[0], ()
    entries = {}
    for remaining, _command, outcome in trial.trace:
        if remaining > 1 and reading not in entries:
            entries[reading] = signatures(reading, recent)[1:]
        recent, reading = (*recent, reading)[-DEPTH:], outcome.observation[0]
    return entries


def specialize(contexts, choices, episodes, traces, baseline):
    broad = dict(baseline)
    outcomes = defaultdict(list)
    for (fold, assigned, score, _readings, _valid), trial in zip(episodes, traces, strict=True):
        reached = first_history(trial)
        for key, action in zip(contexts, assigned, strict=True):
            for history in reached.get(key[1], ()):
                outcomes[history, action, fold].append(score)
    refinements = {}
    for history in {key for key, _, _ in outcomes}:
        current = broad.get((0, history[1], 0), ())
        parent = [outcomes[history, current, fold] for fold in (0, 1)]
        if min(map(len, parent)) < MIN_REPEATS:
            continue
        for action in choices[1:]:
            if action == current:
                continue
            changed = [outcomes[history, action, fold] for fold in (0, 1)]
            if min(map(len, changed)) < MIN_REPEATS:
                continue
            gain = min(mean(test)-mean(compare) for test, compare in zip(changed, parent, strict=True))
            edit = gain, history, action
            if gain >= MIN_EFFECT and (history[1] not in refinements or edit > refinements[history[1]]):
                refinements[history[1]] = edit
    supplements = tuple((history, action) for _, history, action in sorted(refinements.values(), reverse=True)[:RULE_LIMITS[-1]])
    return (*supplements, *baseline)


def case(identity):
    index, *task = identity
    builders = (partial(fit, condition_on_reach=True), partial(fit, condition_on_reach=True, history_estimator=specialize))
    rows = [dict(arm=arm, **assess(task, build=builder, fit_limit=FIT_BUDGET, panel=PANELS[index]))
            for arm, builder in zip(ARMS, builders, strict=True)]
    if rows[0]['randomized_digest'] != rows[1]['randomized_digest']:
        raise ValueError('the representation comparison must share all fitting trajectories')
    return rows


def report(output, workers):
    roster = [(index, family, law, draw) for index, panel in enumerate(PANELS)
              for family, spec in panel.FAMILIES.items() if spec.qualified
              for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [item for pair in pool.map(case, roster, chunksize=2) for item in pair]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
