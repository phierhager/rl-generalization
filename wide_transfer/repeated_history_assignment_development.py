"""Vary within-episode action assignments while keeping the return fit fixed."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import history_return_live_development as live
from wide_transfer.panel import REGIMES


STEP, REPEATED = ARMS = 'independent_commands', 'repeated_history_commands'
NAMESPACE = 'disclosed-repeated-history-action-assignment'


class Repeated(model.feedback.Uniform):
    def start(self, observation):
        self.assignments = {}
        return model.unwrap(observation), None

    def advance(self, state, _command, observation):
        return model.unwrap(observation), state[0]

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        if state not in self.assignments:
            self.assignments[state] = self.random.choice(self.commands)
        return self.assignments[state]


def assignment_energy(episodes, commands, horizon):
    squared = []
    for words, pressed, _ in episodes:
        contexts = Counter()
        counts = Counter()
        for age, command in enumerate(pressed):
            if command in commands:
                key = words[age], words[age - 1] if age else None
                contexts[key] += 1
                counts[key, command] += 1
        squared.append(sum((counts[key, command] - count / len(commands)) ** 2
                           for key, count in contexts.items() for command in commands) / horizon ** 2)
    return mean(squared)


def fixed(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:fixed:{family}:{draw}'
    results = []
    for arm in ARMS:
        def exploration(commands, fallback):
            return (Repeated(commands, fallback, f'{seed}:assigned') if arm == REPEATED
                    else model.feedback.Uniform(commands, fallback, f'{seed}:assigned'))

        episodes, commands, charge, scope = model.feedback.gather(model.design, family, law, f'{seed}:fit',
                                                                  live.FIT, exploration)
        if len(episodes) != live.FIT or scope:
            raise ValueError('both independent and repeated assignments need authenticated training episodes')
        horizon = model.design.FAMILIES[family].horizon
        features, weights = model.fit_returns(episodes, commands, model.HISTORY, horizon)

        def candidate(_, fallback):
            return live.CheckedPolicy(features, weights, commands, fallback, model.HISTORY)

        evaluated, _, audit_charge, failed = model.feedback.gather(model.design, family, law, f'{seed}:assessment',
                                                                   model.ASSESS, candidate)
        results.append(dict(family=family, law=law, draw=draw, arm=arm, training_charge=charge,
                            assessment_charge=audit_charge, completed=len(evaluated), scope=failed,
                            assignment_energy=assignment_energy(episodes, commands, horizon),
                            gain=mean(raw for _, _, raw in evaluated) if len(evaluated) == model.ASSESS else None))
    return results


def compare(identity, panel=model.design, namespace=NAMESPACE):
    shared, traces = None, {}
    for arm in ARMS:
        exploration = Repeated if arm == REPEATED else None
        row, traces[arm] = live.collect(panel, identity, live.HISTORY, namespace, exploration=exploration)
        if shared is not None and row != shared:
            raise ValueError('match assignment arms on the same world and operating clocks')
        shared = row
    return dict(shared, arms=traces)


def evaluate(identity):
    row = compare(identity)
    fields = {key: row[key] for key in ('family', 'law', 'draw')}
    results = []
    for arm, trace in row['arms'].items():
        common = dict(fields, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            results.append(common)
            continue
        fits = trace['history_return']
        approved = [attempt for attempt in trace['trials'] if attempt['approval'] and attempt['route'] == live.TAG]
        repair = [trial['finish'] - row['switch'] for trial in approved if trial['start'] >= row['switch']]
        scores = trace['scores']
        results.append(dict(common, fits=len(fits), charge=sum(fit['charge'] for fit in fits),
                            scout_declines=sum(fit['stage'] == 'scout_declined' for fit in fits),
                            screen_passes=sum(fit['stage'] == 'screen_passed' for fit in fits),
                            approvals=len(approved), repaired=bool(repair), repair=min(repair, default=None),
                            early=scores['early']['gain'], sampled=scores['sampled']['gain'],
                            final=scores['final']['gain'], active=scores['final']['active'],
                            cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                            raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--fixed', action='store_true')
    args = cli.parse_args()
    draws = range(args.first_draw, args.first_draw + args.draws)
    roster = (product(model.design.NOMINATIONS, REGIMES, draws) if args.fixed else
              ((family, law, draw) for family, draw in product(model.design.FAMILIES, draws)
               for law in model.design.regimes(family)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        study = fixed if args.fixed else evaluate
        write_csv(args.output, [row for group in pool.map(study, roster) for row in group])
