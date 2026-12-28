"""Nominate delay-aware feedback through the original protected admission and repair."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_representation_development as feedback
from wide_transfer import variable_length_program_service_development as portfolio
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform


REFERENCE, PRIMARY = ARMS = 'frozen_service', 'checked_delay_aware_feedback'
TAG = 'checked_delayed_feedback'
NAMESPACE = 'disclosed-live-delay-aware-feedback'
FIT, CALIBRATION, SCREEN = 32, 8, 6
MIN_PREDICTION_ADVANTAGE, MIN_MODAL_ACCURACY = .05, .60
BASE_RESTORE, BASE_EXTENSION, BASE_FALLBACK = portfolio.restore, portfolio.extend_windows, portfolio.window_fallback
slot = portfolio.slot


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, fields = rules[0][0]
    if tag != TAG:
        return BASE_RESTORE(reference, horizon, rules, evidence=evidence)
    delay, policy, transitions = fields
    return DeadlineController(feedback.Actor(reference.fallback, delay, dict(policy), dict(transitions)))


def plausibly_dense(passive):
    if passive is None:
        return False
    paths, _ = passive
    counts = Counter()
    changes, points = 0, 0
    for path in paths:
        words = tuple(map(int, path))
        counts.update(words)
        changes += sum(a != b for a, b in zip(words, words[1:]))
        points += len(words) - 1
    return (1 < len(counts) <= 32 and points > 0 and changes / points >= .12
            and max(counts.values()) <= .68 * counts.total())


def replay(trials, reference, capability, seed, stats):
    if not trials.clean or trials.available() < FIT + CALIBRATION + SCREEN + slot.RESERVE:
        return ()
    stats['fit_trials'] += 1
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    uniform = DeadlineController(Uniform(commands, reference.fallback, f'{seed}:delayed-feedback-exploration'))
    samples = trials.gather(uniform, FIT + CALIBRATION, 'delayed_feedback_trials')
    if len(samples) != FIT + CALIBRATION:
        return ()
    episodes = [(*feedback.evidence.words_and_commands(trial, include_terminal=True), raw - trials.floor)
                for trial, raw in samples]
    train, calibration = episodes[:FIT], episodes[FIT:]
    words = tuple(sorted({word for reading, _, _ in train for word in reading[:-1]}))
    if not 1 < len(words) <= 32:
        return ()
    learned = [feedback.transition_map(feedback.transition_rows(train, delay), 8) for delay in feedback.DELAYS]
    inspected = [feedback.predict_score(feedback.transition_rows(calibration, delay), learned[delay], len(words))
                 for delay in feedback.DELAYS]
    best, second = sorted(feedback.DELAYS, key=lambda delay: inspected[delay], reverse=True)[:2]
    prediction, accuracy = inspected[best]
    if best == 0 or prediction - inspected[second][0] < MIN_PREDICTION_ADVANTAGE or accuracy < MIN_MODAL_ACCURACY:
        return ()
    stats['delay_checks'] += 1
    stats['last_delay'] = best
    policy, transitions = feedback.make_policy(words, commands, learned[best], train, best)
    fields = best, tuple(sorted(policy.items())), tuple(sorted(transitions.items()))
    rules = (((TAG, True, fields), ()),)
    actor = restore(reference, trials.span - 1, rules, evidence=True)
    tested = trials.gather(actor, SCREEN, 'independent_delayed_feedback_return')
    if len(tested) == SCREEN and mean(raw for _, raw in tested) - trials.floor >= slot.MIN_GAIN * (1. - trials.floor):
        stats['nominations'] += 1
        return rules
    return ()


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, repair=None, **options):
    owns = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owns:
        return BASE_FALLBACK(trials, reference, capability, seed, archive, **options)
    start = trials.world.spent
    try:
        if owns and trials.available() >= slot.ARCHIVE + slot.RESERVE:
            rules, gain = archive
            actor = restore(reference, trials.span - 1, rules, evidence=True)
            checked = trials.gather(actor, slot.ARCHIVE, 'delayed_feedback_archive_recheck')
            if len(checked) == slot.ARCHIVE and mean(raw for _, raw in checked) - trials.floor >= slot.RETAINED * gain:
                stats['archive_rechecks'] += 1
                return rules, 'delayed_feedback_rechecked'
        if owns and repair is not None:
            proposal = repair(trials, reference, capability, seed, archive)
            if proposal or not trials.clean:
                return proposal, 'delayed_feedback_graph_candidate' if proposal else 'unverified_delayed_feedback_graph'
        passive = captured.get(trials, {}).get('baseline')
        if owns or plausibly_dense(passive):
            proposal = replay(trials, reference, capability, seed, stats)
            if proposal or not trials.clean:
                return proposal, 'delayed_feedback_candidate' if proposal else 'unverified_delayed_feedback'
    finally:
        stats['charge'] += trials.world.spent - start
    return BASE_FALLBACK(trials, reference, capability, seed, None, **options)


def extend(trials, reference, capability, seed, archive, *, captured, stats, **options):
    delayed = partial(reconsider, captured=captured, stats=stats)
    with patch.object(portfolio, 'window_fallback', delayed):
        return BASE_EXTENSION(trials, reference, capability, seed, archive, captured=captured, **options)


@contextmanager
def checked_delay_route(stats):
    prior = portfolio.combined.baseline.prior
    with (patch.multiple(portfolio, restore=restore, extend_windows=partial(extend, stats=stats)),
          patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, TAG))):
        yield


def delay_counts():
    return dict(fit_trials=0, delay_checks=0, last_delay=0, nominations=0, archive_rechecks=0, charge=0)


def run(design, identity, arm, namespace=NAMESPACE):
    stats = delay_counts()
    if arm == REFERENCE:
        return portfolio.run(design, identity, portfolio.REBIND, namespace, after_windows=True)[0], stats
    with checked_delay_route(stats):
        return portfolio.run(design, identity, portfolio.REBIND, namespace, after_windows=True)[0], stats


def compare(identity):
    family, law, draw = identity
    rows, shared = [], None
    for arm in ARMS:
        record, stats = run(feedback.PANELS[family], identity, arm)
        outcome, = record.pop('arms').values()
        if shared is not None and shared != record:
            raise ValueError('keep the same family, edit and clocks for both live policies')
        shared = record
        edit, scores = record['switch'], outcome['scores']
        repairs = [trial['finish'] - edit for trial in outcome['trials'] if trial['approval']
                   and trial['route'] == TAG and trial['start'] >= edit]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **stats, early=scores['early']['gain'],
                         final=scores['final']['gain'], cumulative=outcome['cumulative_gain'],
                         active=scores['final']['active'], initial=outcome['initial'],
                         repaired=min(repairs, default=None), pre_alarm=outcome['pre_alarm'] is not None,
                         raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(feedback.PANELS, range(args.first_draw, args.first_draw + args.draws))
             for law in feedback.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
