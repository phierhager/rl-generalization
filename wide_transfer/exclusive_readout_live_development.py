"""Audit and repair decisions supported by exclusive action-conditioned replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import exclusive_readout_development as pure


live = pure.live
TAG = 'checked_exclusive_reply_policy'
NAMESPACE = 'disclosed-live-exclusive-reply-repair'
ARMS = 'frozen', 'fresh_checked', 'rechecked_structure'
RECHECK, MIN_RECHECK_WINDOWS = 6, 12
BASE_COLLECT, BASE_RESTORE = live.collect, live.restore


class CheckedReader(pure.Reader):
    def __init__(self, reference, frame, commands, polarity, binding, alphabets):
        super().__init__(reference, frame, commands, polarity, binding)
        self.alphabets = dict(zip(commands, alphabets, strict=True))

    @staticmethod
    def reading(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    def start(self, observation):
        return super().start(observation), True

    def advance(self, snapshot, action, observation):
        current, clean = snapshot
        _, previous, offset, _ = current
        word = self.reading(observation)
        if word == self.anchor:
            clean = True
        elif (offset is not None and previous != self.request and action in self.alphabets
              and word not in self.passive and word not in self.alphabets[action]):
            clean = False
        return super().advance(current, action, observation), clean

    def action(self, snapshot, remaining, abort=False):
        current, clean = snapshot
        if not clean:
            return self.reference.action(current[0][1], remaining, abort)
        return super().action(current, remaining, abort)

    def contradiction(self, _snapshot, _action, _result):
        return False


def frame_from(value):
    start, request, passive = value
    return start, request, frozenset(passive)


def actor(reference, specification, binding=None):
    frame, commands, polarity, alphabets, old_binding = specification
    return CheckedReader(reference, frame_from(frame), commands, polarity, old_binding if binding is None else binding,
                         alphabets)


def restore(reference, horizon, rules, *, evidence=False):
    (tag, _, details), _ = rules[0]
    if tag == TAG:
        return live.simple.DeadlineController(actor(reference, details))
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def fit_frame(trials, reference, capability, baseline):
    frame = pure.cadence.boundaries(baseline[0]) if baseline is not None else None
    if frame is None:
        return None
    commands = tuple(sorted(set(capability.allowed_commands) - set(baseline[1].ravel()) - {reference.fallback}))
    reserve = live.service.learner.prior.boundary.RANDOM + 12
    if len(commands) != 3 or trials.available() < pure.SURVEY + 6*pure.SCREEN + pure.CHECK + reserve:
        return None
    observed = pure.probe.gather(trials, pure.Reader(reference, frame, commands), pure.SURVEY, 'exclusive_live_sensing')
    grouped = pure.windows(observed, frame, commands) if observed is not None else ()
    polarity, _, _ = pure.fit_polarity(grouped, commands)
    if not polarity:
        return None
    symbols = tuple(tuple(sorted({word for episode in grouped for window in episode for word in window[command]}))
                    for command in commands)
    start, request, passive = frame
    return (start, request, tuple(sorted(passive))), commands, polarity, symbols, ()


def still_supported(trials, reference, specification):
    observed = pure.probe.gather(trials, actor(reference, specification, ()), RECHECK, 'exclusive_refresh_sensing')
    if observed is None:
        return False
    raw_frame, commands, polarity, alphabets, _ = specification
    grouped = pure.windows(observed, frame_from(raw_frame), commands)
    for offset in range(2):
        fold = [row for episode in grouped[offset::2] for row in episode]
        if len(fold) < MIN_RECHECK_WINDOWS:
            return False
        matches = []
        for window in fold:
            positives = 0
            for command, positive, alphabet in zip(commands, polarity, alphabets, strict=True):
                counts = window[command]
                count = sum(counts.values())
                if count < 2 or not set(counts) <= set(alphabet):
                    return False
                positives += 2*counts[positive] > count
            matches.append(positives == 1)
        if mean(matches) < pure.CONSISTENCY:
            return False
    return True


def choose_binding(trials, reference, specification, repeats):
    commands = specification[1]
    orders = tuple(permutations(commands))
    if trials.available() < len(orders)*repeats + pure.CHECK:
        return ()
    scores = []
    for binding in orders:
        plan = live.simple.DeadlineController(actor(reference, specification, binding))
        evidence = trials.gather(plan, repeats, 'exclusive_live_binding_screen')
        if len(evidence) != repeats:
            return ()
        scores.append((mean(raw for _, raw in evidence), binding))
    _, binding = max(scores)
    plan = live.simple.DeadlineController(actor(reference, specification, binding))
    evidence = trials.gather(plan, pure.CHECK, 'exclusive_live_binding_check')
    if len(evidence) != pure.CHECK or mean(raw for _, raw in evidence)-trials.floor < pure.CHECK_GAIN*(1.-trials.floor):
        return ()
    return (((TAG, True, (*specification[:-1], binding)), ()),)


def collect(trials, reference, capability, seed, archive, *, use_signal, window_counts, mode, counts, reuse, metrics):
    inherited = partial(BASE_COLLECT, use_signal=use_signal, window_counts=window_counts, mode=mode, counts=counts)
    if archive:
        rules, gain = archive
        if rules[0][0][0] != TAG:
            return inherited(trials, reference, capability, seed, archive)
        if reuse and trials.available() >= RECHECK + 6 + pure.CHECK:
            specification = rules[0][0][2]
            if still_supported(trials, reference, specification):
                metrics['supported_refreshes'] += 1
                nomination = choose_binding(trials, reference, specification, 1)
                if nomination:
                    metrics['archive_nominations'] += 1
                    return nomination, 'exclusive_reply_archive'
            if not trials.clean:
                return (), 'unverified_exclusive_refresh'

    evidence = live.service.cadence.evidence
    gather, count = evidence.gather, live.service.learner.prior.boundary.PASSIVE
    baseline = gather(trials, reference, count, 'preview_reference')
    if not trials.clean:
        return (), 'unverified_exclusive_reference'
    specification = fit_frame(trials, reference, capability, baseline)
    if specification is not None:
        metrics['fresh_models'] += 1
        nomination = choose_binding(trials, reference, specification, pure.SCREEN)
        if nomination:
            return nomination, 'exclusive_reply_fresh'
    if not trials.clean:
        return (), 'unverified_exclusive_candidate'

    def cached(source, actor, samples, stage):
        if source is trials and samples == count and stage in ('preview_reference', 'asynchronous_reference'):
            return baseline
        return gather(source, actor, samples, stage)

    with patch.object(evidence, 'gather', cached):
        return inherited(trials, reference, capability, seed, None)


def evaluate(panel, identity, arm):
    metrics = dict(fresh_models=0, supported_refreshes=0, archive_nominations=0)
    prior = live.service.learner.prior
    if arm == ARMS[0]:
        result, _ = live.evaluate(panel, identity, 'return_map', namespace=NAMESPACE)
    else:
        with (patch.multiple(live, restore=restore, collect=partial(collect, reuse=arm == ARMS[2], metrics=metrics)),
              patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, TAG))):
            result, _ = live.evaluate(panel, identity, 'return_map', namespace=NAMESPACE)
    trace, = result['arms'].values()
    values = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == TAG]
    repairs = [trial['finish']-result['switch'] for trial in values if trial['start'] >= result['switch']]
    return dict(live.simple.summarize(identity, arm, result), **metrics, admitted=len(values),
                exclusive_repair=min(repairs, default=None))


def compare(identity):
    family, _, _ = identity
    if family in pure.disclosed.NOMINATIONS:
        panel = pure.disclosed
    elif family in live.recent.NOMINATIONS:
        panel = live.recent
    else:
        panel = live.simple.disclosed.panel(family)
    return [evaluate(panel, identity, arm) for arm in ARMS]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(pure.FAMILIES, live.recent.regimes(live.recent.tasks.WAVE),
                    range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
