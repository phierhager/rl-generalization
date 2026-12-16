"""Offer fixed-cost wide-history candidates through the protected live service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import event_vocabulary_development as vocabulary
from wide_transfer import history_return_live_development as live


SHORT, FREQUENT, ONSETS = ARMS = ('existing_compact_fit', *vocabulary.ARMS)
NAMESPACE, MODE = 'disclosed-live-wide-history', 'wide_public_stream'
BUDGET = 48
ORIGINAL_NOMINATION, ORIGINAL_RESTORE = live.nominate, live.restore
history, continuation = vocabulary.history, vocabulary.continuation


def program(fitted, weights, commands):
    rows = tuple(tuple(map(float, row)) for row in weights)
    effects = tuple(tuple(map(float, row)) for row in fitted.successor)
    payload = tuple(fitted.readings.labels), rows, effects, commands
    return (((live.TAG, MODE, payload), ()),)


class LiveContinuation(continuation.CheckedContinuation):
    def record(self):
        policy = self.candidate
        fitted = policy.representation
        return dict(program=program(fitted, policy.weights, policy.commands), fallback=self.fallback)

    def contradiction(self, _context, _action, _outcome):
        return False


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if (tag, mode) != (live.TAG, MODE):
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    readings, weights, effects, commands = payload
    fitted = history.StreamHistory((), commands, horizon, history.STREAM, readings)
    fitted.successor = np.asarray(effects)
    actor = history.Policy(fitted, np.asarray(weights), commands, reference.fallback)
    return live.DeadlineController(LiveContinuation(actor, reference, continuation.CONTINUE,
                                                      dict(unknown_actions=0, resumptions=0)))


def nominate(trials, reference, commands, seed, mode, *, exploration=None, arm):
    scouting, gather = [], trials.gather

    def retain(actor, count, label):
        records = gather(actor, count, label)
        if label == 'history_return_scout':
            scouting.extend(records)
        return records

    with patch.object(trials, 'gather', retain):
        old, stage = ORIGINAL_NOMINATION(trials, reference, commands, seed, mode, exploration=exploration)
    remaining = BUDGET - live.SCOUT
    if stage != 'scout_declined' or len(scouting) != live.SCOUT or not trials.clean:
        return old, stage
    data = live.histories(scouting)
    observed = {word for words, actions, _ in data for word in words[:len(actions)]}
    if len(observed) <= live.ALPHABET or trials.available() < remaining + live.SCREEN:
        return old, stage
    assigned = exploration(commands, reference.fallback, f'{seed}:wide-history-return')
    extra = gather(live.DeadlineController(assigned), remaining, 'wide_history_return_fit')
    if len(extra) != remaining:
        return (), 'wide_incomplete'
    data += live.histories(extra)
    selected = vocabulary.onsets(data) if arm == ONSETS else None
    fitted, weights, _ = history.fit_terminal(data, commands, trials.span-1, history.STREAM, selected)
    rules = program(fitted, weights, commands)
    actor = restore(None, reference, trials.span-1, rules)
    tested = gather(actor, live.SCREEN, 'wide_history_return_screen')
    if len(tested) == live.SCREEN and mean(raw for _, raw in tested) >= trials.floor + live.MIN_GAIN * (1. - trials.floor):
        return rules, 'wide_screen_passed'
    return (), 'wide_screen_declined'


def compare(panel, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        if arm == SHORT:
            row, arms[arm] = live.collect(panel, identity, live.HISTORY, namespace, exploration=history.assignment.Repeated)
        else:
            with patch.multiple(live, nominate=partial(nominate, arm=arm), restore=restore):
                row, arms[arm] = live.collect(panel, identity, live.HISTORY, namespace,
                                              exploration=history.assignment.Repeated)
        if shared is not None and shared != row:
            raise ValueError('pair all vocabulary arms on their worlds and operating clocks')
        shared = row
    return dict(shared, arms=arms)


def evaluate(identity):
    result = compare(history.panel, identity)
    family, law, draw = identity
    rows = []
    for arm, trace in result['arms'].items():
        common = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            rows.append(common)
            continue
        findings, scores = trace['history_return'], trace['scores']
        rows.append(dict(common, offered=sum(fit['stage'] == 'wide_screen_passed' for fit in findings),
                         wide_screens=sum(fit['stage'].startswith('wide_screen') for fit in findings),
                         history_charge=sum(fit['charge'] for fit in findings),
                         assessment_losses=sum(score['raw_loss'] for score in scores.values()),
                         early=scores['early']['gain'], sampled=scores['sampled']['gain'], final=scores['final']['gain'],
                         cumulative=trace['cumulative_gain'], active=scores['final']['active'], exposed=trace['exposed'],
                         raw=trace['any_raw_loss'], scope=trace['scope_failure'], paid=trace['paid_loss']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panel = history.panel
    roster = ((family, law, draw) for family, draw in product(panel.FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in panel.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
