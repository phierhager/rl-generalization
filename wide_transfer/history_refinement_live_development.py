"""Compare protected local policy tests and a longer fit after a declined screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_live_development as live
from wide_transfer import protected_history_policy_refinement as refinement
from wide_transfer import retained_reading_assignment_development as disclosed
from wide_transfer.cue_localized_return_development import FAMILIES


SHORT, MORE, DIRECT = ARMS = 'short_history_service', 'extend_terminal_fit', 'direct_protected_refinement'
NAMESPACE = 'disclosed-live-protected-history-refinement'
ORIGINAL_NOMINATION, ORIGINAL_RESTORE = live.nominate, live.restore
PANELS = {**disclosed.PANELS, disclosed.disclosed.REFUSAL: disclosed.disclosed}


class RecordedSubstitution(refinement.LocalSubstitution):
    def record(self):
        return dict(super().record(), replacement=self.replacement)


def programs(features, weights, commands, mode, replacement=None):
    coefficients = tuple(tuple(map(float, row)) for row in weights)
    specification = tuple(features.labels), coefficients, commands, replacement
    return (((live.TAG, mode, specification), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != live.TAG or len(payload) != 4:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    readings, coefficients, commands, replacement = payload
    features = live.model.PublicFeatures({word: index for index, word in enumerate(readings)})
    if replacement is not None:
        key, command = replacement
        replacement = tuple(key), command
    return live.DeadlineController(RecordedSubstitution(features, np.asarray(coefficients), commands,
                                                         reference.fallback, mode, replacement))


def shortlist(trials, reference, commands, mode, data):
    features, weights = live.model.fit_returns(data, commands, mode, trials.span-1)
    changes = [None, *refinement.nominate(data, features, weights, commands)]
    choices = []
    for replacement in changes:
        rules = programs(features, weights, commands, mode, replacement)
        actor = restore(None, reference, trials.span-1, rules)
        result = trials.gather(actor, refinement.SCREEN, 'local_history_comparison')
        if len(result) != refinement.SCREEN:
            return ()
        choices.append((mean(payout for _, payout in result), rules))
    _, chosen = max(choices, key=lambda row: row[0])
    allowance = refinement.ADDITIONAL - len(changes) * refinement.SCREEN
    if allowance:
        actor = restore(None, reference, trials.span-1, choices[0][1])
        if len(trials.gather(actor, allowance, 'matched_initial_history')) != allowance:
            return ()
    return chosen


def nominate(trials, reference, commands, seed, mode, *, exploration=None, arm):
    collected, repeat, gather = [], [], trials.gather

    def preserve(actor, count, label):
        raw = gather(actor, count, label)
        if label in ('history_return_scout', 'history_return_fit'):
            collected.extend(raw)
        if label == 'history_return_fit':
            repeat.append(actor)
        return raw

    with patch.object(trials, 'gather', preserve):
        old, stage = ORIGINAL_NOMINATION(trials, reference, commands, seed, mode, exploration=exploration)
    if stage != 'screen_declined' or not trials.clean or trials.available() < refinement.ADDITIONAL + live.SCREEN:
        return old, stage
    if arm == DIRECT:
        rules = shortlist(trials, reference, commands, mode, live.histories(collected))
    else:
        fresh = trials.gather(repeat[0], refinement.ADDITIONAL, 'extended_history_return_fit')
        if len(fresh) != refinement.ADDITIONAL:
            return (), 'incomplete_extension'
        features, weights = live.model.fit_returns(live.histories(collected + fresh), commands, mode, trials.span-1)
        rules = programs(features, weights, commands, mode)
    if not rules or not trials.clean:
        return (), 'incomplete_refinement'
    actor = restore(None, reference, trials.span-1, rules)
    screen = trials.gather(actor, live.SCREEN, 'extended_history_return_screen')
    if len(screen) == live.SCREEN and mean(payout for _, payout in screen) >= trials.floor + live.MIN_GAIN * (1. - trials.floor):
        return rules, 'extension_screen_passed'
    return (), 'extension_screen_declined'


def compare(panel, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        if arm == SHORT:
            row, arms[arm] = live.collect(panel, identity, live.HISTORY, namespace,
                                          exploration=disclosed.assignment.Repeated)
        else:
            with patch.multiple(live, nominate=partial(nominate, arm=arm), restore=restore):
                row, arms[arm] = live.collect(panel, identity, live.HISTORY, namespace,
                                              exploration=disclosed.assignment.Repeated)
        if shared is not None and shared != row:
            raise ValueError('match all refinement arms on the same operating clocks and world')
        shared = row
    return dict(shared, arms=arms)


def evaluate(identity):
    row = compare(PANELS[identity[0]], identity)
    family, law, draw = identity
    output = []
    for arm, trace in row['arms'].items():
        fields = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            output.append(fields)
            continue
        scores = trace['scores']
        histories = trace['history_return']
        output.append(dict(fields, early=scores['early']['gain'], sampled=scores['sampled']['gain'],
                           final=scores['final']['gain'], cumulative=trace['cumulative_gain'],
                           final_active=scores['final']['active'], exposure=trace['exposed'],
                           raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                           extended=sum(fit['stage'].startswith('extension_screen') for fit in histories),
                           offered=sum(fit['stage']=='extension_screen_passed' for fit in histories),
                           charged=sum(fit['charge'] for fit in histories)))
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    sequence = product((*FAMILIES, disclosed.disclosed.REFUSAL), range(args.first_draw, args.first_draw + args.draws))
    roster = ((family, law, draw) for family, draw in sequence for law in PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
