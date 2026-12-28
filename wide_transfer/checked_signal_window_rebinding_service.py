"""Recheck a validated observation window before learning a new commitment map."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_signal_window_service as previous


windows, prior, signal = previous.windows, previous.prior, previous.windows.prior
BASE_COLLECT = prior.collect
TAG = windows.TAG
NAMESPACE = 'disclosed-live-signal-window-rebinding'
MINIMUM_WINDOW_LIFT = .05
QUERY_ACCURACY = .90


def train(trials, reference, cap, seed, archive, accelerated, *, paired_screen=False):
    needed = 3 * signal.SURVEY + windows.FIT + windows.SCREEN
    if archive or trials.available() < needed:
        return previous.LEGACY_TRAIN(trials, reference, cap, seed, archive, accelerated)
    frame = windows.survey(trials, reference, cap)
    return choose(trials, reference, frame, seed, paired_screen=paired_screen)


def choose(trials, reference, frame, seed, *, paired_screen=False):
    proposals, scores, _ = windows.fit(trials, reference, frame, seed, paired_screen=paired_screen)
    adaptive = proposals.get('adaptive')
    if not adaptive:
        return (), 'window_unresolved', False
    window = adaptive[0][0][1]
    lift = (scores[window] - scores[0]) * len(frame[-1]) / (windows.SCREEN * (1. - trials.floor))
    if window and (lift >= MINIMUM_WINDOW_LIFT or 'fixed' not in proposals):
        return adaptive, 'window_candidate', False
    (_, _, (frame, table)), receipt = proposals['fixed'][0]
    return (((signal.TAG, 'persistent', (frame, table, True)), receipt),), 'whole_history_candidate', False


def checked_gain(trials, actor, gain, stage):
    count = prior.signals.COMMITMENT_CHECK
    logs = trials.gather(actor, count, stage)
    return len(logs) == count and mean(raw for _, raw in logs) - trials.floor >= .8 * gain


def recheck_frame(trials, reference, cap, drive):
    count = prior.signals.RECHECK
    baseline = windows.evidence.gather(trials, reference, count, 'window_recheck_landmarks')
    landmarks = signal.landmarks(baseline[0]) if baseline is not None else None
    if landmarks is None:
        return None
    idle, request = landmarks
    commands = tuple(sorted(set(cap.allowed_commands) - set(baseline[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return None
    alternatives = (drive, *(command for command in commands if command != drive)) if drive in commands else commands
    for channel in alternatives:
        found = windows.channel_evidence(trials, reference, idle, request, channel, count, 'window_recheck_channel')
        if found is None:
            return None
        labels, strength = found
        if labels and strength >= .75:
            return request, idle, channel, labels, commands
    return None


def rebind(trials, reference, frame, window, table, gain):
    commands = frame[-1]
    if set(table) != set(commands):
        return ()
    candidates = np.asarray(tuple(permutations(table)))
    weights = np.full(len(candidates), 1. / len(candidates))

    def assign(label):
        return min(commands, key=lambda command: abs(weights[candidates[:, label] == command].sum() - .5))

    explorer = windows.WindowSignal(reference, frame, window, assign, measured=True)
    actor = windows.evidence.DeadlineController(explorer)
    positive = 0
    for _ in range(prior.signals.SHORT_QUERIES):
        item = trials.sample(actor, 'window_decision_permutation')
        if item is None:
            break
        if explorer.choice is None:
            continue
        label, action = explorer.choice
        success = item[1] > trials.floor
        positive += success
        weights *= np.where((candidates[:, label] == action) == success, QUERY_ACCURACY, 1. - QUERY_ACCURACY)
        weights /= weights.sum()
        winner = weights.argmax()
        if positive >= 2 and weights[winner] >= prior.signals.SHORT_CONFIDENCE:
            proposed = windows.rules_for(frame, window, map(int, candidates[winner]))
            complete = windows.restore(reference, trials.span - 1, proposed, evidence=True)
            return proposed if checked_gain(trials, complete, gain, 'window_rebound_check') else ()
    return ()


def collect(trials, reference, cap, seed, archive, *, use_signal):
    if archive and archive[0][0][0][0] == TAG:
        rules, gain = archive
        (_, window, (old, table)), _ = rules[0]
        actor = windows.restore(reference, trials.span - 1, rules, evidence=True)
        if checked_gain(trials, actor, gain, 'window_archive_recheck'):
            return rules, 'retained_event_policy'
        frame = recheck_frame(trials, reference, cap, old[2]) if trials.clean else None
        proposed = rebind(trials, reference, frame, window, table, gain) if frame else ()
        if proposed or not trials.clean:
            return proposed, 'decision_rebound' if proposed else 'unverified_window_archive'
        archive = None
    return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal)


def evaluate(design, identity, namespace):
    with (patch.multiple(prior, collect=collect, restore=previous.restore, DECLARED_ROUTES=(*prior.DECLARED_ROUTES, TAG)),
          patch.multiple(prior.signals, train=train, matches=previous.matches)):
        return prior.evaluate(design, identity, namespace, use_signal=True)


def compare(identity):
    family, _, _ = identity
    design = windows.design if family == signal.FAMILY else windows.external
    arms = (
        ('whole_history_service', prior.evaluate(design, identity, NAMESPACE, use_signal=True)),
        ('checked_window_service', previous.evaluate(design, identity, NAMESPACE)),
        ('window_rebinding_service', evaluate(design, identity, NAMESPACE)),
    )
    return [previous.summarize(identity, arm, result) for arm, result in arms]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(windows.FAMILIES, windows.design.regimes(signal.FAMILY),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
