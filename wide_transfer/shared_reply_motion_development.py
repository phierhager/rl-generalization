"""Check whether incompatible reply vocabularies can avoid costly extra surveys."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_overlap_evidence_budget as budget
from wide_transfer import checked_overlap_rebinding_development as rebinding
from wide_transfer import checked_overlap_service as reply
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_live_development as live
from wide_transfer import event_motion_service as dynamics
from wide_transfer import shared_program_external as disclosure


ACQUIRE = reply.acquire
MOTION_RUN = dynamics.run
ARMS = 'event_motion', 'reply_first', 'compatible_reply'


def guarded(trials, reference, commands, idle, seed, source, archive):
    detected = reply.overlap.layout(source, commands)
    if detected is None:
        return (), False
    plan, _ = detected
    symbols = {*plan.cues, plan.settled}
    body = {word for words, _ in source for word in words if word not in symbols}
    if len(body) > 5:
        return (), False
    return ACQUIRE(trials, reference, commands, idle, seed, source, archive)


class OverlapLayout:
    families = disclosure.FAMILIES
    reference = staticmethod(disclosure.reference)
    ceiling = staticmethod(disclosure.ceiling)
    Episodes = disclosure.Episodes


def case(identity):
    family, law, draw = identity
    layout = motion.Layout(True) if family != disclosure.tasks.OVERLAP else OverlapLayout()
    seed = f'disclosed-shared-reply-motion:{family}:{draw}'
    clocks = live.evaluation.live
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*clocks.EDIT)
    times = dict(early=switch + clock.randint(*clocks.EARLY), sampled=switch + clock.randint(*clocks.LATE),
                 final=switch + clocks.WIDTH)
    width = layout.ceiling(family, law) - layout.families[family].baseline
    output = []
    for arm in ARMS:
        learner = dynamics if arm == 'event_motion' else reply
        with (patch.object(dynamics, 'run', partial(MOTION_RUN, goal_geometry=True)),
              patch.multiple(reply, acquire=guarded if arm == 'compatible_reply' else ACQUIRE,
                             learn_responses=budget.short, reuse_goal=rebinding.reuse_goal)):
            log = live.collect(layout, family, law, switch, seed, learner)
        with patch.object(live.scoring, 'restore', learner.restore):
            verified = live.evaluation.summarize(layout, family, law, seed, log, switch, times, width)
        sources = [item['fitted']['source'] for item in log['attempts']]
        stages = ('learn_delayed_reply_roles', 'event_motion_source')
        probes = {stage: sum(sum(item[0] == stage for item in entries) for entries in sources) for stage in stages}
        output.append(dict(family=family, law=law, draw=draw, arm=arm, early=verified['scores']['early']['gain'],
                           final=verified['scores']['final']['gain'], active=verified['scores']['final']['active'],
                           route=verified['trials'][0]['route'], initial=verified['initial'] is not None,
                           paid=verified['paid_loss'], raw=verified['any_raw_loss'], scope=verified['scope_failure'],
                           **probes))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    families = motion.first.TRAILER, motion.second.SLOSH, disclosure.tasks.OVERLAP
    laws = ('observation',) if args.smoke else ('stationary', 'observation')
    draws = (2098820,) if args.smoke else range(2098830, 2098838)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(families, laws, draws), chunksize=2) for row in batch])
