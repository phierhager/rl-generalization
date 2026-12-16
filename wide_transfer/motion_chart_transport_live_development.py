"""Compare motion goal transport and fresh fitting after arbitrary-time changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_live_development as live
from wide_transfer import motion_chart_transport_service as motion
from wide_transfer import reachable_capture_development as disclosed
from wide_transfer import transported_reply_service as baseline


SETTINGS = dict(reuse_anonymous=True, challenge_repair=True, isolate_reply_lags=True)
ARMS = {
    'observed_motion': SimpleNamespace(run=partial(baseline.run, **SETTINGS), restore=baseline.restore),
    'motion_transport': SimpleNamespace(run=partial(motion.run, **SETTINGS), restore=motion.restore),
}
ESCALATION_ARMS = {
    'motion_transport': ARMS['motion_transport'],
    'short_then_extended': SimpleNamespace(run=partial(motion.run, fast_archive=True, **SETTINGS),
                                           restore=motion.restore),
}


def case(identity, *, escalation=False):
    family, law, draw = identity
    layout = disclosed.fixture(family)
    source = 'disclosed-motion-escalation' if escalation else 'disclosed-live-motion-transport'
    seed = f'{source}:{family}:{draw}'
    timing = live.evaluation.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*timing.EDIT)
    times = dict(early=switch + clock.randint(*timing.EARLY), sampled=switch + clock.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    width = layout.ceiling(family, law) - layout.families[family].baseline
    result = []
    for arm, method in (ESCALATION_ARMS if escalation else ARMS).items():
        history = live.collect(layout, family, law, switch, seed, method)
        with patch.object(live.scoring, 'restore', method.restore):
            outcome = live.evaluation.summarize(layout, family, law, seed, history, switch, times, width)
        attempts = [trial for trial in outcome['trials'][1:] if trial['start'] >= switch]
        charged = [row for attempt in history['attempts'] if attempt['start'] >= switch for row in attempt['fitted']['source']]
        checks = sum(stage.startswith('transported_motion_') for stage, *_ in charged)
        repairs = [trial for trial in attempts if trial['approval']]
        alarm = [time - switch for time, _ in outcome['alarms'] if time >= switch]
        record = dict(family=family, law=law, draw=draw, arm=arm, early=outcome['scores']['early']['gain'],
                      final=outcome['scores']['final']['gain'], cumulative=outcome['cumulative_gain'],
                      initial_route=outcome['trials'][0]['route'], first_repair=repairs[0]['route'] if repairs else None,
                      active=outcome['scores']['final']['active'], recertified=outcome['recertified'],
                      rechecks=checks, reused=sum(trial['reused'] for trial in repairs),
                      fit=sum(trial['fit_charge'] for trial in attempts), delay=outcome['duration'],
                      alarm=min(alarm) if alarm else None, exposed=outcome['exposed'], raw=outcome['any_raw_loss'],
                      paid=outcome['paid_loss'], scope=outcome['scope_failure'])
        if escalation:
            completed = [attempt for attempt in history['attempts'] if attempt['start'] >= switch]
            stages = [(attempt['approved'], {label for label, *_ in attempt['fitted']['source']}) for attempt in completed]
            record.update(short_checks=sum('motion_short_held_check' in labels for _, labels in stages),
                          short_approvals=sum(approved and 'motion_short_held_check' in labels
                                              and 'motion_held_source' not in labels for approved, labels in stages))
        result.append(record)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--fast-archive', action='store_true')
    args = parser.parse_args()
    families = disclosed.FAMILIES
    laws = ('observation',) if args.smoke else ('observation', 'stationary', 'dynamics', 'aliased', 'misdirected')
    if args.fast_archive:
        draws = (2100899,) if args.smoke else range(2100900, 2100908)
    else:
        draws = (2100859,) if args.smoke else range(2100860, 2100876)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        run = partial(case, escalation=args.fast_archive)
        write_csv(args.output, [row for batch in pool.map(run, product(families, laws, draws), chunksize=1)
                               for row in batch])
