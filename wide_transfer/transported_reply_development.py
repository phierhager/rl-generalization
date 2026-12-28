"""Measure revalidation when a delayed reply channel gains or loses source labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_live_development as evaluation
from wide_transfer import observed_dynamics_external as mailbox
from wide_transfer import observed_dynamics_service as prior
from wide_transfer import shared_program_external as disclosed
from wide_transfer import transported_reply_service as transported


SETTINGS = dict(reuse_anonymous=True, challenge_repair=True, isolate_reply_lags=True)
ARMS = {
    'fresh_goal': SimpleNamespace(run=partial(prior.run, **SETTINGS), restore=prior.restore),
    'transported_goal': SimpleNamespace(run=partial(transported.run, **SETTINGS), restore=transported.restore),
}
NAMED, ANONYMOUS, MAILBOX = 'masked_after_edit', 'labeled_after_edit', mailbox.tasks.MAILBOX


class ProjectedService(disclosed.tasks.DualService):
    initially_masked = False

    def observe(self, regime, active):
        if self.initially_masked == bool(regime == 'observation' and active):
            return super().observe(regime, active)
        word = super().observe('stationary', False)
        if self.REPORT <= word < self.REPORT + 4:
            word = self.REPORT + (word - self.REPORT) % 2
        return self.coded(word, regime, active)


class InitiallyAnonymous(ProjectedService):
    initially_masked = True


def fixture(configuration):
    if configuration == MAILBOX:
        return SimpleNamespace(Episodes=mailbox.Episodes, reference=mailbox.reference, ceiling=mailbox.ceiling,
                               families=mailbox.FAMILIES), MAILBOX
    family = disclosed.tasks.OVERLAP
    process = ProjectedService if configuration == NAMED else InitiallyAnonymous

    def episodes(name, law, switch, seed):
        with patch.object(disclosed, 'TASKS', {**disclosed.TASKS, name: process}):
            return disclosed.Episodes(name, law, switch, seed)

    return SimpleNamespace(Episodes=episodes, reference=disclosed.reference, ceiling=disclosed.ceiling,
                           families=disclosed.FAMILIES), family


def case(identity):
    configuration, law, draw = identity
    task, family = fixture(configuration)
    seed = f'disclosed-reply-transport:{configuration}:{draw}'
    timing = evaluation.evaluation.live
    calendar = Random(f'{seed}:clocks')
    switch = calendar.randint(*timing.EDIT)
    times = dict(early=switch + calendar.randint(*timing.EARLY), sampled=switch + calendar.randint(*timing.LATE),
                 final=switch + timing.WIDTH)
    width = task.ceiling(family, law) - task.families[family].baseline
    output = []
    for arm, method in ARMS.items():
        history = evaluation.collect(task, family, law, switch, seed, method)
        with patch.object(evaluation.scoring, 'restore', method.restore):
            score = evaluation.evaluation.summarize(task, family, law, seed, history, switch, times, width)
        completed = [t for t in score['trials'][1:] if t['approval'] and t['start'] >= switch]
        charged = [row[0] for attempt in history['attempts'] if attempt['start'] >= switch
                   for row in attempt['fitted']['source']]
        output.append(dict(configuration=configuration, law=law, draw=draw, arm=arm,
                           initial_route=score['trials'][0]['route'],
                           first_repair_route=completed[0]['route'] if completed else None,
                           final_route=completed[-1]['route'] if completed else None,
                           early=score['scores']['early']['gain'], final=score['scores']['final']['gain'],
                           cumulative=score['cumulative_gain'], active=score['scores']['final']['active'],
                           delay=score['duration'], fit=completed[0]['fit_charge'] if completed else None,
                           recertified=score['recertified'], reused=sum(t['reused'] for t in completed),
                           transported_trials=sum(stage.startswith('cross_readout_goal_') for stage in charged),
                           raw=score['any_raw_loss'], paid=score['paid_loss'], scope=score['scope_failure']))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--mailbox', action='store_true')
    args = parser.parse_args()
    configurations = (MAILBOX,) if args.mailbox else (NAMED, ANONYMOUS)
    laws = ('observation',) if args.smoke else ('observation', 'stationary', 'aliased', 'misdirected')
    if args.smoke:
        draws = (2100640,)
    else:
        first = 2100680 if args.mailbox else 2100650
        draws = range(first, first + 16)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(configurations, laws, draws), chunksize=1)
                               for row in batch])
