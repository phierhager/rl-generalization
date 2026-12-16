"""Measure live response repair and adversarial withdrawal on disclosed overlap."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_overlap_service as method
from wide_transfer import decision_program_evaluation as evaluator
from wide_transfer import decision_program_portfolio as baseline
from wide_transfer import public_graph_transfer as scoring
from wide_transfer import shared_program_external as design


ARMS = {'shared': (baseline, True), 'exact_reply': (method, False), 'challenged_reply': (method, True)}


def collect(family, law, switch, seed, learner, challenge):
    world = design.Episodes(family, law, switch, f'{seed}:world')
    try:
        stream = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        with evaluator.live.fault_clock(world):
            return learner.run(world, design.reference(world), stream, world.baseline, lambda _: world.raw,
                               archive=True, renew=True, motion_watch=True, probe_pairs=challenge)
    finally:
        world.close()


def case(identity):
    law, draw = identity
    family = design.tasks.OVERLAP
    seed = f'disclosed-live-reply-overlap:{family}:{draw}'
    live = evaluator.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*live.EDIT)
    times = dict(early=switch + clock.randint(*live.EARLY), sampled=switch + clock.randint(*live.LATE),
                 final=switch + live.WIDTH)
    width = design.ceiling(family, law) - design.FAMILIES[family].baseline
    results = []
    for arm, (learner, challenge) in ARMS.items():
        history = collect(family, law, switch, seed, learner, challenge)
        with patch.object(scoring, 'restore', learner.restore):
            result = evaluator.summarize(design, family, law, seed, history, switch, times, width)
        outcomes = result['scores']
        attempts = result['trials']
        alarms = result['alarms']
        results.append(dict(law=law, draw=draw, arm=arm, switch=switch, initial=result['initial'] is not None,
                            route=attempts[0]['route'], early=outcomes['early']['gain'], final=outcomes['final']['gain'],
                            active=outcomes['final']['active'], early_active=outcomes['early']['active'],
                            cumulative=result['cumulative_gain'], exposed=result['exposed'], raw=result['any_raw_loss'],
                            paid=result['paid_loss'], scope=result['scope_failure'], delay=result['duration'],
                            recertified=result['recertified'], reused=sum(t['reused'] for t in attempts[1:]),
                            reply_alarms=sum(cause == 'checked_reply_roles_changed' for _, cause in alarms),
                            circuit_alarms=sum(cause == 'command_pair_pressure_loss' for _, cause in alarms),
                            pre_alarm=result['pre_alarm'], first_alarm=result['alarm']))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        laws, draws = ('observation', 'misdirected'), (2098670,)
    else:
        laws = ('stationary', 'dynamics', 'observation', 'objective', 'actions', 'aliased', 'misdirected')
        draws = range(2098680, 2098688)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(laws, draws), chunksize=2) for row in batch])
