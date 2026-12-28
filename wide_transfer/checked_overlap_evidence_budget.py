"""Check whether a short fresh survey can validate archived reply roles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_overlap_development as overlap
from wide_transfer import checked_overlap_live_development as live
from wide_transfer import checked_overlap_rebinding_development as rebinding
from wide_transfer import checked_overlap_service as method
from wide_transfer import cyclic_motion_service as cycle


SURVEY = 8
LABEL = 'learn_delayed_reply_roles'
FULL = method.learn_responses


def short(trials, reference, plan, active, drives, seed, archive):
    if not archive:
        return FULL(trials, reference, plan, active, drives, seed, archive)
    actor = cycle.discovery.base.exploration.Uniform(active, fallback=reference.fallback, seed=f'{seed}:{LABEL}')
    first = cycle.interventions.histories(trials, actor, SURVEY, LABEL)
    candidate = overlap.infer_responses(first, plan, drives, required=SURVEY)
    validation = cycle.interventions.histories(trials, actor, SURVEY, LABEL)
    confirmed = overlap.infer_responses(validation, plan, drives, required=SURVEY)
    if candidate is not None and candidate == confirmed:
        return candidate
    remaining = overlap.RESPONSE - len(first) - len(validation)
    extra = cycle.interventions.histories(trials, actor, remaining, LABEL)
    return overlap.infer_responses(first + validation + extra, plan, drives)


def case(identity):
    law, draw = identity
    family = live.design.tasks.OVERLAP
    seed = f'disclosed-short-reply-survey:{family}:{draw}'
    timing = live.evaluator.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*timing.EDIT)
    times = dict(early=switch + clock.randint(*timing.EARLY), sampled=switch + clock.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    width = live.design.ceiling(family, law) - live.design.FAMILIES[family].baseline
    results = []
    for shortened in (False, True):
        with patch.multiple(method, learn_responses=short if shortened else FULL, reuse_goal=rebinding.reuse_goal):
            history = live.collect(family, law, switch, seed, method, True)
        with patch.object(live.scoring, 'restore', method.restore):
            outcome = live.evaluator.summarize(live.design, family, law, seed, history, switch, times, width)
        fit = tuple(item['fitted'] for item in history['attempts'] if item['start'] >= switch)
        measurements = sum(sum(stage[0] == LABEL for stage in proof['source']) for proof in fit)
        results.append(dict(law=law, draw=draw, shortened=shortened, initial=outcome['initial'] is not None,
                            early=outcome['scores']['early']['gain'], final=outcome['scores']['final']['gain'],
                            active=outcome['scores']['final']['active'], cumulative=outcome['cumulative_gain'],
                            delay=outcome['duration'], measurements=measurements, recertified=outcome['recertified'],
                            reused=sum(item['reused'] for item in outcome['trials'][1:]),
                            raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('observation',) if args.smoke else ('observation', 'objective', 'actions', 'misdirected')
    draws = (2098760,) if args.smoke else range(2098770, 2098786)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(laws, draws), chunksize=2) for row in batch])
