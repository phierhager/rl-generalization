"""Measure admission, withdrawal and repair with checked composition of replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_reply_composition_service as checked
from wide_transfer import event_motion_live_development as live
from wide_transfer import structure_transport_external as queue
from wide_transfer import transported_reply_development as fixtures
from wide_transfer import transported_reply_service as existing


SETTINGS = dict(reuse_anonymous=True, challenge_repair=True, isolate_reply_lags=True)
METHODS = {
    'transport': SimpleNamespace(run=partial(existing.run, **SETTINGS), restore=existing.restore),
    'checked_composition': SimpleNamespace(run=partial(checked.run, **SETTINGS), restore=checked.restore),
    'revalidated_composition': SimpleNamespace(run=partial(checked.run, **SETTINGS, reuse_composition=True),
                                               restore=checked.restore),
    'rapid_revalidation': SimpleNamespace(run=partial(checked.run, **SETTINGS, reuse_composition=True, rapid_archive=True),
                                          restore=checked.restore),
}
FAMILIES = (fixtures.NAMED, fixtures.ANONYMOUS, fixtures.MAILBOX, queue.tasks.QUEUE)


def fixture(configuration):
    if configuration == queue.tasks.QUEUE:
        layout = SimpleNamespace(Episodes=queue.Episodes, families=queue.FAMILIES,
                                 reference=queue.reference, ceiling=queue.ceiling)
        return layout, configuration
    return fixtures.fixture(configuration)


def case(identity, *, selective=False):
    configuration, law, draw = identity
    layout, family = fixture(configuration)
    seed = f'disclosed-live-checked-reply-composition:{configuration}:{draw}'
    timing = live.evaluation.live
    calendar = Random(f'{seed}:clocks')
    switch = calendar.randint(*timing.EDIT)
    times = dict(early=switch + calendar.randint(*timing.EARLY), sampled=switch + calendar.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    width = layout.ceiling(family, law) - layout.families[family].baseline
    rows = []
    methods = METHODS
    if selective:
        revised = SimpleNamespace(run=partial(checked.run, **SETTINGS, reuse_composition=True, rapid_archive=True,
                                              selective=True), restore=checked.restore)
        methods = {'rapid_revalidation': METHODS['rapid_revalidation'], 'relevant_labels': revised}
    for arm, learner in methods.items():
        history = live.collect(layout, family, law, switch, seed, learner)
        with patch.object(live.scoring, 'restore', learner.restore):
            outcome = live.evaluation.summarize(layout, family, law, seed, history, switch, times, width)
        records = outcome['trials']
        after = [trial for trial in records[1:] if trial['start'] >= switch and trial['approval']]
        probes = sum(phase[0] == 'protected_adjacent_requests'
                     for attempt in history['attempts'] for phase in attempt['fitted']['source'])
        short = sum(phase[0] == 'rapid_reply_scaffold'
                    for attempt in history['attempts'] for phase in attempt['fitted']['source'])
        rows.append(dict(configuration=configuration, law=law, draw=draw, arm=arm,
                         initial=records[0]['route'], initial_approval=records[0]['approval'],
                         early=outcome['scores']['early']['gain'], final=outcome['scores']['final']['gain'],
                         cumulative=outcome['cumulative_gain'], delay=outcome['duration'],
                         recertified=outcome['recertified'], exposed=outcome['exposed'],
                         active=outcome['scores']['final']['active'], reuse=sum(item['reused'] for item in after),
                         probes=probes, rapid_scout_trials=short,
                         last_repair=after[-1]['route'] if after else None, raw=outcome['any_raw_loss'],
                         paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--selective', action='store_true')
    args = parser.parse_args()
    laws = ('observation', 'stationary') if args.smoke else ('stationary', 'observation', 'objective', 'aliased', 'misdirected')
    families = (fixtures.ANONYMOUS, queue.tasks.QUEUE) if args.selective else FAMILIES
    if args.selective:
        draws = (2101719,) if args.smoke else range(2101740, 2101756)
    else:
        draws = (2101719,) if args.smoke else range(2101720, 2101736)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate = partial(case, selective=args.selective)
        write_csv(args.output, [row for batch in pool.map(evaluate, product(families, laws, draws), chunksize=1)
                               for row in batch])
