"""Reuse the live protection rules with empirically selected readout windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_signal_windows_development as windows
from wide_transfer import checked_variable_history_service as prior


TAG = windows.TAG
LEGACY_TRAIN, LEGACY_MATCH, LEGACY_RESTORE = prior.signals.train, prior.signals.matches, prior.restore
NAMESPACE = 'disclosed-live-signal-window-selection'


def train(trials, reference, cap, seed, archive, accelerated):
    needed = 3 * windows.prior.SURVEY + windows.FIT + windows.SCREEN
    if archive or trials.available() < needed:
        return LEGACY_TRAIN(trials, reference, cap, seed, archive, accelerated)
    frame = windows.survey(trials, reference, cap)
    proposals, _, _ = windows.fit(trials, reference, frame, seed)
    rule = proposals.get('adaptive', ())
    return rule, 'window_candidate' if rule else 'window_unresolved', False


def matches(policy, episode):
    if not isinstance(policy, windows.WindowSignal):
        return LEGACY_MATCH(policy, episode)
    words, _ = windows.evidence.path(episode)
    if not words or words[0] != policy.idle:
        return False
    observed = windows.sequence(words, policy.idle, policy.request)
    if len(observed) < windows.prior.MIN_READS or set(observed) - set(policy.labels):
        return False
    indices = tuple(policy.index[word] for word in observed)
    counts = tuple(indices.count(rank) for rank in range(len(policy.labels)))
    return windows.decision(counts, indices, policy.window) is not None


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return windows.restore(reference, horizon, rules, evidence=evidence)
    return LEGACY_RESTORE(reference, horizon, rules, evidence=evidence)


def evaluate(design, identity, namespace):
    with (patch.multiple(prior, restore=restore, DECLARED_ROUTES=(*prior.DECLARED_ROUTES, TAG)),
          patch.multiple(prior.signals, train=train, matches=matches)):
        return prior.evaluate(design, identity, namespace, use_signal=True)


def compare(identity):
    family, law, draw = identity
    design = windows.design if family == windows.prior.FAMILY else windows.external
    matched = (prior.evaluate(design, identity, NAMESPACE, use_signal=True), evaluate(design, identity, NAMESPACE))
    return [summarize(identity, arm, row)
            for arm, row in zip(('whole_history_service', 'checked_window_service'), matched, strict=True)]


def summarize(identity, arm, row):
    family, law, draw = identity
    outcome, = row['arms'].values()
    releases = [trial for trial in outcome['trials'] if trial['approval']]
    repairs = [trial for trial in releases if row['switch'] <= trial['start'] <= trial['finish'] <= row['clocks']['final']]
    return dict(family=family, law=law, draw=draw, arm=arm, initial=outcome['initial'] is not None,
                final_active=outcome['scores']['final']['active'], exposed=outcome['exposed'],
                window_releases=sum(trial['route'] == TAG for trial in releases),
                repair_delay=repairs[0]['finish'] - row['switch'] if repairs else None,
                loss=outcome['any_raw_loss'] or any(score['raw_loss'] for score in outcome['scores'].values()),
                paid=outcome['paid_loss'], scope=outcome['scope_failure'], cumulative=outcome['cumulative_gain'],
                **{label: score['gain'] for label, score in outcome['scores'].items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(windows.FAMILIES, windows.design.regimes(windows.prior.FAMILY),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
