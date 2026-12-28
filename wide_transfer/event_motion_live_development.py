"""Compare the shared learner with checked event and motion history in live disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import decision_program_evaluation as evaluation
from wide_transfer import decision_program_portfolio as shared
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_service as events
from wide_transfer import public_graph_transfer as scoring


ARMS = {'shared': shared, 'event_history': events}


def collect(layout, family, law, switch, seed, method):
    world = layout.Episodes(family, law, switch, f'{seed}:world')
    try:
        stream = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        with evaluation.live.fault_clock(world):
            return method.run(world, layout.reference(world), stream, world.baseline, lambda _: world.raw,
                              archive=True, renew=True, motion_watch=True, probe_pairs=True)
    finally:
        world.close()


def case(identity):
    family, law, jitter, draw = identity
    layout = motion.Layout(jitter)
    seed = f'disclosed-live-variable-capture:{family}:{draw}'
    live = evaluation.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*live.EDIT)
    times = dict(early=switch + clock.randint(*live.EARLY), sampled=switch + clock.randint(*live.LATE),
                 final=switch + live.WIDTH)
    width = layout.ceiling(family, law) - layout.families[family].baseline
    rows = []
    for arm, learner in ARMS.items():
        history = collect(layout, family, law, switch, seed, learner)
        with patch.object(scoring, 'restore', learner.restore):
            score = evaluation.summarize(layout, family, law, seed, history, switch, times, width)
        trials, assessments = score['trials'], score['scores']
        reused = sum(trial['reused'] for trial in trials if trial['start'] >= switch)
        history_entry = sum(trial['route'] == events.history.TAG and trial['approval'] for trial in trials)
        diagnosed = tuple(cause for _, cause in score['alarms'])
        rows.append(dict(family=family, law=law, jitter=jitter, draw=draw, arm=arm, switch=switch,
                         initial=score['initial'] is not None, initial_route=trials[0]['route'],
                         early=assessments['early']['gain'], final=assessments['final']['gain'],
                         active=assessments['final']['active'], cumulative=score['cumulative_gain'],
                         delay=score['duration'], recertified=score['recertified'], reused=reused,
                         history_entry=history_entry, event_alarms=diagnosed.count('checked_renewal_events_changed'),
                         pressure_losses=diagnosed.count('command_pair_pressure_loss'), alarms=len(diagnosed),
                         exposed=score['exposed'], raw=score['any_raw_loss'], paid=score['paid_loss'], scope=score['scope_failure'],
                         fit=sum(trial['fit_charge'] for trial in trials)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    families = (motion.first.TRAILER, motion.second.SLOSH)
    if args.smoke:
        roster = product(families, ('observation',), (True,), (2096700,))
    else:
        roster = product(families, ('stationary', 'dynamics', 'observation', 'objective', 'actions', 'aliased', 'misdirected'),
                         (False, True), range(2096710, 2096718))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, roster, chunksize=2) for row in batch])
