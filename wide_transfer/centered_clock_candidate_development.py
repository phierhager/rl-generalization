"""Use protected fitting returns to center the next candidate comparison."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import matched_clock_candidate_development as previous
from wide_transfer.decision_switch_audit import changed_decision


service, clock, learner, live = previous.service, previous.clock, previous.learner, previous.live
FAMILIES = previous.FAMILIES
ARMS = 'uncentered_matched_screen', 'pooled_return_center'
NAMESPACE = 'disclosed-pooled-return-center'
PRIOR_COUNT = 4


def center_estimates(returns):
    by_reading = defaultdict(list)
    for observations, _, excess in returns:
        by_reading[observations[0]].append(excess)
    center = mean(excess for _, _, excess in returns)
    return {reading: (sum(values) + PRIOR_COUNT * center) / (len(values) + PRIOR_COUNT)
            for reading, values in by_reading.items()}, center


def select(trials, reference, rules, seed, counts, *, predictions, centered):
    actors = tuple(clock.restore(reference, trials.span - 1, item, evidence=True) for item in rules)
    schedule = [0, 1] * (live.SCREEN // 2)
    Random(f'{seed}:matched-clock-choice').shuffle(schedule)
    context, pooled = predictions
    sums, common, exposed = [0., 0.], 0., [0, 0]
    for branch in schedule:
        sampled = trials.sample(actors[branch], 'protected_matched_clock_choice')
        if sampled is None:
            return ()
        trial, raw = sampled
        excess = raw - trials.floor
        if changed_decision(trial, actors[1 - branch]):
            prediction = context.get(trial.observation[0], pooled) if centered else 0.
            common += prediction
            sums[branch] += excess - prediction
            exposed[branch] += 1
            counts['sum_unadjusted_square'] += (2 * excess) ** 2
            counts['sum_adjusted_square'] += (2 * (excess - prediction)) ** 2
        else:
            common += excess
    estimated = [(common + 2. * total) / len(schedule) for total in sums]
    winner = int(all(exposed) and estimated[1] - estimated[0] >= previous.REQUIRED_LIFT * (1. - trials.floor))
    counts['screens'] += 1
    counts['disagreements'] += sum(exposed)
    if estimated[winner] < live.slot.MIN_GAIN * (1. - trials.floor):
        return ()
    counts['clock_nominations'] += winner
    return rules[winner]


def nominate(*arguments, centered, **options):
    return_trials = learner.return_trials
    predictions = ({}, 0.)

    def fit(*args, **kwargs):
        nonlocal predictions
        returns = return_trials(*args, **kwargs)
        if len(returns) == learner.RETURNS:
            predictions = center_estimates(returns)
        return returns

    def screen(*args):
        return select(*args, predictions=predictions, centered=centered)

    with patch.object(learner, 'return_trials', fit), patch.object(previous, 'screen', screen):
        return previous.nominate(*arguments, **options)


def evaluate(identity):
    family, law, draw = identity
    shared = None
    outcomes = []
    for arm in ARMS:
        counts = dict(screens=0, disagreements=0, clock_nominations=0,
                      sum_unadjusted_square=0., sum_adjusted_square=0.)
        learner_rule = partial(nominate, counts=counts, centered=arm == ARMS[1])
        with patch.object(clock, 'learn', learner_rule), previous.recovery.repaired_evaluation():
            row, _ = service.run(FAMILIES[family], identity, NAMESPACE, service.PRIMARY)
        trace, = row.pop('arms').values()
        if shared is not None and row != shared:
            raise ValueError('compare the centers on shared world draws and clocks')
        shared = row
        outcomes.append(dict(family=family, law=law, draw=draw, arm=arm, **counts,
                             **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                             cumulative=trace['cumulative_gain'], exposed=trace['exposed'], raw=trace['any_raw_loss'],
                             paid=trace['paid_loss'], scope=trace['scope_failure']))
    return outcomes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2275500, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--workers', default=2, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in FAMILIES[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
