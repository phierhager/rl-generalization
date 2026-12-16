"""Check joint motion and reply acquisition on four disclosed environments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aliased_overlap_development as anonymous
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_live_development as evaluation
from wide_transfer import event_motion_service as previous
from wide_transfer import observed_dynamics_service as learned
from wide_transfer import shared_program_external as disclosure


MOTION = (motion.first.TRAILER, motion.second.SLOSH)
NAMED, ANONYMOUS = disclosure.tasks.OVERLAP, 'disclosed_anonymous_dual_service'
FAMILIES = (*MOTION, NAMED, ANONYMOUS)
LAWS = ('stationary', 'dynamics', 'objective', 'observation', 'actions', 'aliased', 'misdirected')
BASELINE = SimpleNamespace(run=partial(previous.run, goal_geometry=True), restore=previous.restore)
REBINDING = SimpleNamespace(run=partial(learned.run, reuse_anonymous=True), restore=learned.restore)
CHALLENGED = SimpleNamespace(run=partial(learned.run, challenge_repair=True), restore=learned.restore)
ISOLATED_WATCH = SimpleNamespace(run=partial(learned.run, reuse_anonymous=True, isolate_reply_lags=True),
                                 restore=learned.restore)
CHECKED_ISOLATED_WATCH = SimpleNamespace(run=partial(learned.run, challenge_repair=True, isolate_reply_lags=True),
                                         restore=learned.restore)


def layout(family):
    if family in MOTION:
        return motion.Layout(True)
    episodes = disclosure.Episodes if family == NAMED else anonymous.Layout.Episodes
    return SimpleNamespace(Episodes=episodes, reference=disclosure.reference, ceiling=disclosure.ceiling,
                           families=disclosure.FAMILIES)


def case(identity, *, comparison='acquisition'):
    family, law, draw = identity
    task = layout(family)
    registered = disclosure.tasks.OVERLAP if family == ANONYMOUS else family
    namespaces = dict(acquisition='disclosed-observed-dynamics', reuse='disclosed-anonymous-goal-reuse',
                      challenge='disclosed-protected-reply-repair', timing='disclosed-isolated-reply-timing')
    namespace = namespaces[comparison]
    seed = f'{namespace}:{family}:{draw}'
    timing = evaluation.evaluation.live
    calendar = Random(f'{seed}:clocks')
    switch = calendar.randint(*timing.EDIT)
    times = dict(early=switch + calendar.randint(*timing.EARLY), sampled=switch + calendar.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    floor = task.families[registered].baseline
    width = task.ceiling(registered, law) - floor
    rows = []
    controls = {
        'acquisition': (('event_motion', BASELINE), ('observed_dynamics', learned)),
        'reuse': (('cold_anonymous_goal', learned), ('rebound_anonymous_goal', REBINDING)),
        'challenge': (('rebound_reply_goal', REBINDING), ('challenged_reply_repair', CHALLENGED)),
        'timing': (('operational_timing_watch', REBINDING), ('isolated_timing_watch', ISOLATED_WATCH),
                   ('checked_isolated_timing_watch', CHECKED_ISOLATED_WATCH)),
    }
    for arm, service in controls[comparison]:
        trace = evaluation.collect(task, registered, law, switch, seed, service)
        with patch.object(evaluation.scoring, 'restore', service.restore):
            result = evaluation.evaluation.summarize(task, registered, law, seed, trace, switch, times, width)
        attempts = result['trials']
        evidence = [entry for attempt in trace['attempts'] for entry in attempt['fitted']['source']]
        measurements = [entry[0] for entry in evidence]
        challenges = [entry for entry in evidence if entry[0] == 'precertification_command_pair']
        alarms = [cause for _, cause in result['alarms']]
        changed = [time - switch for time, _ in result['alarms'] if time >= switch]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=switch, initial=result['initial'] is not None,
                         route=attempts[0]['route'], early=result['scores']['early']['gain'],
                         final=result['scores']['final']['gain'], active=result['scores']['final']['active'],
                         cumulative=result['cumulative_gain'], recertified=result['recertified'], delay=result['duration'],
                         reuse=sum(attempt['reused'] for attempt in attempts[1:]),
                         dynamics_surveys=measurements.count('event_motion_source'),
                         labeled_reply_surveys=measurements.count('learn_delayed_reply_roles'),
                         anonymous_reply_surveys=measurements.count('anonymous_reply_survey'),
                         precertification_challenges=len(challenges),
                         precertification_declines=sum(raw < floor and valid for _, raw, _, valid in challenges),
                         structural_rejections=alarms.count('command_pair_pressure_loss'),
                         early_alarm=min(changed, default=None), false_alarm=sum(time < switch for time, _ in result['alarms']),
                         timing_alarms=alarms.count('isolated_reply_timing_changed'),
                         reply_alarms=alarms.count('checked_reply_roles_changed'),
                         exposed=result['exposed'], raw=result['any_raw_loss'], paid=result['paid_loss'],
                         scope=result['scope_failure']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    design = parser.add_mutually_exclusive_group()
    design.add_argument('--anonymous-recovery', action='store_true')
    design.add_argument('--repair-challenge', action='store_true')
    design.add_argument('--timing-check', action='store_true')
    args = parser.parse_args()
    laws = ('observation', 'misdirected') if args.smoke else LAWS
    draws = (2098878,) if args.smoke else range(2098880, 2098888)
    families = FAMILIES
    comparison = 'acquisition'
    if args.anonymous_recovery:
        comparison = 'reuse'
        families = (ANONYMOUS,)
        laws = ('observation', 'misdirected') if args.smoke else ('dynamics', 'objective', 'observation', 'actions',
                                                                 'aliased', 'misdirected')
        draws = (2098890,) if args.smoke else range(2098910, 2098926)
    if args.repair_challenge:
        comparison = 'challenge'
        families = (NAMED, ANONYMOUS)
        laws = ('observation', 'misdirected') if args.smoke else ('dynamics', 'objective', 'observation', 'actions',
                                                                 'aliased', 'misdirected')
        draws = (2098930,) if args.smoke else range(2098940, 2098948)
    if args.timing_check:
        comparison = 'timing'
        families = (ANONYMOUS,)
        laws = ('stationary', 'dynamics') if args.smoke else LAWS
        draws = (2098950,) if args.smoke else range(2098960, 2098976)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate = partial(case, comparison=comparison)
        write_csv(args.output, [row for batch in pool.map(evaluate, product(families, laws, draws), chunksize=1)
                               for row in batch])
