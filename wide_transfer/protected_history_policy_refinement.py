"""Spend a matched fitting allowance on direct tests of local history-policy changes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import cue_localized_return_development as cues
from wide_transfer import history_return_contrast_development as model
from wide_transfer import history_return_live_development as live
from wide_transfer import retained_reading_assignment_development as prior
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


FIT, ADDITIONAL, SCREEN = 24, 24, 3
TERMINAL, DIRECT = ARMS = 'longer_terminal_fit', 'protected_candidate_refinement'
NAMESPACE = 'disclosed-protected-history-refinement'


def readings(state, word):
    if state is None:
        return word, None, None
    current, latest, _ = state
    return state if word == current else (word, current, latest)


class LocalSubstitution(live.CheckedPolicy):
    def __init__(self, features, weights, commands, fallback, mode, replacement):
        super().__init__(features, weights, commands, fallback, mode)
        self.replacement = replacement

    def start(self, observation):
        return super().start(observation), readings(None, model.unwrap(observation))

    def advance(self, state, command, observation):
        previous, history = state
        return super().advance(previous, command, observation), readings(history, model.unwrap(observation))

    def action(self, state, remaining, abort=False):
        previous, history = state
        if self.replacement is not None and not abort and previous[0] != self.features.unknown:
            key, command = self.replacement
            if history == key:
                return command
        return super().action(previous, remaining, abort)


def nominate(data, features, weights, commands):
    signaled = defaultdict(list)
    for observations, pressed, _ in data:
        history, traces = None, features.zero
        for word in observations[:len(pressed)]:
            code = features.word(word)
            history = readings(history, word)
            if code != features.unknown:
                scores = features.features(code, traces, model.HISTORY) @ weights
                signaled[history].append(scores)
            traces = features.update(traces, code)
    offers = []
    reference = commands.index(KEEP)
    for history, scores in signaled.items():
        predicted = np.asarray(scores)
        incumbent = predicted.argmax(axis=1)
        upside = float(np.mean(np.max(predicted, axis=1) - predicted[:, reference]))
        for index, command in enumerate(commands):
            changed = int(np.count_nonzero(incumbent != index))
            if changed:
                downside = float(np.mean(np.max(predicted, axis=1) - predicted[:, index]))
                priority = upside * np.sqrt(changed) - downside * np.sqrt(len(scores))
                offers.append((priority, history, command))
    by_reading, selected = set(), []
    for _, history, command in sorted(offers, key=lambda value: value[0], reverse=True):
        if history[0] not in by_reading:
            by_reading.add(history[0])
            selected.append((history, command))
    return selected[:ADDITIONAL // SCREEN - 1]


def evaluate(identity):
    family, law, draw = identity
    panel = prior.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    scout, commands, charge, invalid = model.feedback.gather(panel, family, law, f'{seed}:scout', live.SCOUT,
        lambda permitted, fallback: model.feedback.Uniform(permitted, fallback, f'{seed}:scout-actions'))
    first, first_commands, fit, failed = model.feedback.gather(panel, family, law, f'{seed}:initial', FIT - live.SCOUT,
        lambda permitted, fallback: prior.assignment.Repeated(permitted, fallback, f'{seed}:initial-actions'))
    extra, extra_commands, added, unsafe = model.feedback.gather(panel, family, law, f'{seed}:extra', ADDITIONAL,
        lambda permitted, fallback: prior.assignment.Repeated(permitted, fallback, f'{seed}:extra-actions'))
    if invalid or failed or unsafe or commands != first_commands or commands != extra_commands:
        raise ValueError('require matched protected fitting histories')
    horizon = panel.FAMILIES[family].horizon
    train = scout + first
    if len(train) != FIT or len(extra) != ADDITIONAL:
        raise ValueError('each route needs its complete fitting allowance')
    features, weights = model.fit_returns(train, commands, model.HISTORY, horizon)
    more_features, more_weights = model.fit_returns(train + extra, commands, model.HISTORY, horizon)

    def account(seed_suffix, count, public, value, replacement):
        return model.feedback.gather(panel, family, law, f'{seed}:{seed_suffix}', count,
            lambda _, fallback: LocalSubstitution(public, value, commands, fallback, model.HISTORY, replacement))

    replacements = [None, *nominate(train, features, weights, commands)]
    screened, spent = [], 0
    for index, replacement in enumerate(replacements):
        returns, _, paid, rejected = account(f'probe:{index}', SCREEN, features, weights, replacement)
        if rejected or len(returns) != SCREEN:
            raise ValueError('a proposed refinement needs the complete protected comparison')
        spent += paid
        screened.append((mean(raw for _, _, raw in returns), replacement))
    _, selected = max(screened, key=lambda item: item[0])
    remaining = ADDITIONAL - len(replacements) * SCREEN
    if remaining:
        unused, _, extra_paid, rejected = account('matching-incumbent', remaining, features, weights, None)
        if rejected or len(unused) != remaining:
            raise ValueError('charge the complete matched protected budget')
        spent += extra_paid
    rows = []
    for arm, public, value, replacement, fitting in ((TERMINAL, more_features, more_weights, None, added),
                                                      (DIRECT, features, weights, selected, spent)):
        tested, _, paid, scope = account('assessment', model.ASSESS, public, value, replacement)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, planned_fitting_resets=FIT + ADDITIONAL,
                         fitting_charge=charge + fit + fitting,
                         assessment_charge=paid, evaluated=len(tested), scope=scope,
                         refined=replacement is not None, tested_replacements=len(replacements) - 1,
                         gain=mean(raw for _, _, raw in tested) if len(tested) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2279400)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(cues.FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, cases) for row in group])
