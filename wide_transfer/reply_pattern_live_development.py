"""Offer learned joint replies through the existing protected live service."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_portfolio as portfolio
from wide_transfer import reply_pattern_development as patterns
from wide_transfer.envelope_learner import DeadlineController


replies, pure = portfolio.adaptive.replies, patterns.exclusive
prior = portfolio.programs.live.service.learner.prior
BASE_RESTORE, BASE_COLLECT = portfolio.programs.BASE_RESTORE, replies.BASE_COLLECT
ARMS = 'existing_service', 'joint_reply_fallback'
TAG, NAMESPACE = 'checked_joint_reply_pattern', 'disclosed-live-joint-reply-patterns'
RECHECK = 6


def pattern_counts():
    return dict(checked_alphabets=0, pattern_charge=0, archive_charge=0, nominations=0, rechecks=0)


class CheckedPattern(patterns.PatternReader):
    def __init__(self, reference, frame, commands, labels, table):
        super().__init__(reference, frame, commands, labels, (patterns.FULL, (), dict(table)))
        self.alphabets = dict(zip(commands, labels, strict=True))

    @staticmethod
    def reading(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    def start(self, observation):
        return super().start(observation), True

    def advance(self, snapshot, action, observation):
        state, clean = snapshot
        _, before, offset, _ = state
        word = self.reading(observation)
        if word == self.anchor:
            clean = True
        elif (offset is not None and before != self.request and action in self.alphabets
              and word not in self.passive and word not in self.alphabets[action]):
            clean = False
        return super().advance(state, action, observation), clean

    def action(self, snapshot, remaining, abort=False):
        state, clean = snapshot
        return (super().action(state, remaining, abort) if clean else
                self.reference.action(state[0][1], remaining, abort))

    def contradiction(self, _state, _action, _outcome):
        return False


def restore(reference, horizon, rules, *, evidence=False):
    (tag, _, details), _ = rules[0]
    if tag == TAG:
        encoded_frame, commands, labels, table = details
        actor = CheckedPattern(reference, replies.frame_from(encoded_frame), commands, labels, table)
        return DeadlineController(actor)
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def merged(surveys):
    if not surveys:
        return None
    if len({words.shape[1] for words, _ in surveys}) != 1:
        return None
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*surveys, strict=True))


def nominate(trials, reference, capability, seed, baseline, surveys, counts, *, fresh_survey=False):
    start = trials.world.spent
    try:
        reserve = prior.boundary.RANDOM + 12
        fits = patterns.FIT + patterns.SCREEN + reserve
        if not trials.clean or trials.available() < fits:
            return ()
        if baseline is None and fresh_survey:
            if trials.available() < fits + prior.boundary.PASSIVE + pure.SURVEY:
                return ()
            baseline = pure.probe.gather(trials, reference, prior.boundary.PASSIVE, 'pattern_reply_reference')
        frame = pure.cadence.boundaries(baseline[0]) if baseline is not None else None
        if frame is None or not trials.clean:
            return ()
        commands = tuple(sorted(set(capability.allowed_commands) - set(baseline[1].ravel()) - {reference.fallback}))
        if not 3 <= len(commands) <= 4:
            return ()
        history = merged(surveys)
        if history is None and fresh_survey and trials.available() >= fits + pure.SURVEY:
            history = pure.probe.gather(trials, pure.Reader(reference, frame, commands), pure.SURVEY,
                                        'pattern_reply_survey')
        if history is None:
            return ()
        groups = pure.windows(history, frame, commands)
        labels = patterns.agree_labels(groups, commands)
        if not labels or trials.available() < fits:
            return ()
        counts['checked_alphabets'] += 1
        folds = patterns.collect_returns(trials, reference, seed, frame, commands, labels)
        if not folds:
            return ()
        _, _, table = patterns.fit_layout(chain.from_iterable(folds), patterns.FULL, ())
        if not table:
            return ()
        opening, request, passive = frame
        details = (opening, request, tuple(sorted(passive))), commands, labels, tuple(sorted(table.items()))
        rules = (((TAG, True, details), ()),)
        actor = restore(reference, trials.span - 1, rules, evidence=True)
        checked = trials.gather(actor, patterns.SCREEN, 'checked_joint_pattern_return')
        if len(checked) != patterns.SCREEN or mean(raw for _, raw in checked) - trials.floor < pure.CHECK_GAIN * (1. - trials.floor):
            return ()
        counts['nominations'] += 1
        return rules
    finally:
        counts['pattern_charge'] += trials.world.spent - start


def fallback(trials, reference, capability, seed, archive, *, captured, pattern_stats, **options):
    existing_pattern = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not existing_pattern:
        return BASE_COLLECT(trials, reference, capability, seed, archive, **options)
    if existing_pattern:
        rules, previous = archive
        if trials.available() >= RECHECK:
            policy = restore(reference, trials.span - 1, rules, evidence=True)
            start = trials.world.spent
            outcomes = trials.gather(policy, RECHECK, 'joint_pattern_archive_return_check')
            pattern_stats['archive_charge'] += trials.world.spent - start
            if len(outcomes) == RECHECK and mean(raw for _, raw in outcomes) - trials.floor >= .8 * previous:
                pattern_stats['rechecks'] += 1
                return rules, 'policy_rechecked'
        if not trials.clean:
            return (), 'unverified_joint_pattern_archive'
    observed = captured.get(trials, {})
    rules = nominate(trials, reference, capability, seed, observed.get('baseline'), observed.get('survey', ()),
                     pattern_stats, fresh_survey=existing_pattern)
    if rules or not trials.clean:
        return rules, 'joint_reply_pattern_candidate' if rules else 'unverified_joint_reply_pattern'
    return BASE_COLLECT(trials, reference, capability, seed, None, **options)


def run_case(panel, identity, arm, namespace):
    counts = pattern_counts()
    if arm == ARMS[0]:
        result = portfolio.evaluate(panel, identity, portfolio.PRIMARY, namespace)
    else:
        captured = defaultdict(lambda: {'survey': []})
        gather = pure.probe.gather

        def capture(trials, actor, count, stage):
            observed = gather(trials, actor, count, stage)
            if stage == 'preview_reference':
                captured[trials]['baseline'] = observed
            elif stage == 'exclusive_live_sensing' and observed is not None:
                captured[trials]['survey'].append(observed)
            return observed

        with (patch.object(pure.probe, 'gather', capture),
              patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, TAG)),
              patch.object(portfolio.programs, 'BASE_RESTORE', restore),
              patch.object(replies, 'BASE_COLLECT', partial(fallback, captured=captured, pattern_stats=counts))):
            result = portfolio.evaluate(panel, identity, portfolio.PRIMARY, namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['joint_reply_patterns'] = counts
    return result


def evaluate(panel, identity, arm):
    result = run_case(panel, identity, arm, NAMESPACE)
    trace, = result['arms'].values()
    counts = trace.get('joint_reply_patterns') or pattern_counts()
    approved = [row for row in trace.get('trials', ()) if row['approval'] and row['route'] == TAG]
    repairs = [row['finish'] - result['switch'] for row in approved if row['start'] >= result['switch']]
    return dict(family=identity[0], law=identity[1], draw=identity[2], arm=arm, **counts,
                refused=trace.get('refused', False), spent=trace['spent'],
                early_gain=trace.get('scores', {}).get('early', {}).get('gain', 0.),
                final_gain=trace.get('scores', {}).get('final', {}).get('gain', 0.),
                final_active=trace.get('scores', {}).get('final', {}).get('active', False),
                cumulative_gain=trace.get('cumulative_gain', 0.), pattern_admitted=len(approved),
                first_pattern_repair=min(repairs, default=None),
                has_exposure=trace.get('exposed', False), raw_loss=trace.get('any_raw_loss', False),
                paid_loss=trace.get('paid_loss', False), scope_failure=trace.get('scope_failure', False))


def compare(identity):
    panel = patterns.PANELS.get(identity[0], patterns.concurrent)
    return [evaluate(panel, identity, arm) for arm in ARMS]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = [(family, law, draw) for family, panel in (*patterns.PANELS.items(),
                                                     (patterns.concurrent.REFUSAL, patterns.concurrent))
             for law, draw in product(panel.regimes(family), range(args.first_draw, args.first_draw + args.draws))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
