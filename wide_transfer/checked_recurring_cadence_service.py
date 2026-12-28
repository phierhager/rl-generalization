"""Revalidate recurring sensing landmarks and commitments in live protected service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_window_service as combined
from wide_transfer import recurring_window_cadence_development as cadence


window, prior, coherent = combined.window, combined.prior, combined.coherent
TAG = cadence.TAG
BASE_COLLECT, BASE_RENEWAL, BASE_RESTORE = window.collect, coherent.Renewal, combined.restore
NAMESPACE = 'disclosed-live-recurring-cadence'
MIN_RECURRENCES, RECHECK_CHANNEL = 3, 4


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return cadence.restore(reference, horizon, rules, evidence=evidence)
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def rebind(trials, reference, cap, seed, archive, *, omit_old=False, passive=None):
    rules, gain = archive
    if not omit_old:
        candidate = cadence.restore(reference, trials.span - 1, rules, evidence=True)
        if window.checked_gain(trials, candidate, gain, 'cadence_archive_recheck'):
            return rules, 'retained_event_policy'
    (_, stride, (previous, _)), _ = rules[0]
    old = cadence.Frame(*previous)
    if passive is None:
        passive = cadence.evidence.gather(trials, reference, prior.signals.RECHECK, 'cadence_recheck_landmarks')
    limits = cadence.boundaries(passive[0]) if passive is not None else None
    if limits is None:
        return (), 'cadence_landmarks_unresolved'
    commands = tuple(sorted(set(cap.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return (), 'cadence_command_scope_unresolved'
    channels = (old.drive, *(command for command in commands if command != old.drive)) if old.drive in commands else commands
    for drive in channels:
        frame = cadence.Frame(*limits, drive, stride)
        records = cadence.evidence.gather(trials, cadence.Cadence(reference, frame), RECHECK_CHANNEL, 'cadence_recheck_drive')
        if records is None:
            break
        labels, strength = cadence.support(records[0], frame)
        if labels and strength >= 1.:
            rebound = cadence.choose(trials, reference, replace(frame, labels=labels), commands, seed,
                                     fit=2, check=6, minimum=.8 * gain)
            if rebound:
                return rebound, 'decision_rebound'
    return (), 'cadence_map_unresolved'


def collect(trials, reference, cap, seed, archive, *, use_signal):
    if archive:
        if archive[0][0][0][0] != TAG:
            return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal)
        rebound, stage = rebind(trials, reference, cap, seed, archive)
        if rebound or not trials.clean:
            return rebound, stage
    gather, count = cadence.evidence.gather, prior.boundary.PASSIVE
    baseline = gather(trials, reference, count, 'preview_reference')
    if not trials.clean:
        return (), 'unverified_public_history'
    needed = 9 * cadence.SURVEY + 6 * cadence.FIT + 2 * cadence.CHECK
    if baseline is not None and trials.available() >= needed and cadence.boundaries(baseline[0]):
        options, commands = cadence.survey(trials, reference, cap, baseline)
        frame = max(options, key=options.get) if options else None
        rules = cadence.choose(trials, reference, frame, commands, seed)
        if rules or not trials.clean:
            return rules, 'cadence_candidate' if rules else 'cadence_failed_scope'

    def cached(source, actor, samples, stage):
        if source is trials and samples == count and stage in ('preview_reference', 'asynchronous_reference'):
            return baseline
        return gather(source, actor, samples, stage)

    with patch.object(cadence.evidence, 'gather', cached):
        return BASE_COLLECT(trials, reference, cap, seed, None, use_signal=use_signal)


class Renewal(BASE_RENEWAL):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.misses = 0

    def pair_wrapper(self, pair):
        inherited = super().pair_wrapper(pair)

        def record(native, checked, reference, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = inherited(native, checked, reference, policy, mode, order, score, floor)
            actor = getattr(policy, 'base', None)
            if changed:
                self.misses = 0
            if isinstance(actor, cadence.Cadence):
                if changed:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
                episode, _, baseline, _, receipts = result
                if (self.motion_watch and episode and baseline and mode == self.capability.catalogue.ordinary
                        and all(valid for _, valid in receipts)):
                    streams = cadence.reports(cadence.evidence.path(episode)[0], actor.pattern)
                    supported = sum(bool(group) and set(group) <= set(actor.pattern.labels) for group in streams)
                    self.misses = 0 if supported >= MIN_RECURRENCES else self.misses + 1
            return result

        return record

    def watch_type(self, watch):
        inherited, renewal = super().watch_type(watch), self

        class Watch(inherited):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and renewal.misses >= 2:
                    renewal.misses = 0
                    return 'recurring_readout_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), cadence.Cadence):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def evaluate(design, identity, *, recurring):
    if recurring:
        with (patch.multiple(combined, restore=restore), patch.multiple(coherent, Renewal=Renewal),
              patch.object(window, 'collect', collect), patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, TAG))):
            return combined.evaluate(design, identity, NAMESPACE, signal_fit=combined.timing.train)
    return combined.evaluate(design, identity, NAMESPACE, signal_fit=combined.timing.train)


def compare(identity):
    family, law, draw = identity
    design = cadence.design if family == cadence.FAMILY else window.windows.external
    rows = []
    for arm, recurring in (('single_or_coherent', False), ('checked_recurring_cadence', True)):
        case = evaluate(design, identity, recurring=recurring)
        active, = case['arms'].values()
        approved = [trial for trial in active['trials'] if trial['approval'] and trial['route'] == TAG]
        repaired = [trial for trial in approved if trial['start'] >= case['switch']]
        rows.append(dict(window.previous.summarize(identity, arm, case), cadence_releases=len(approved),
                         cadence_repairs=len(repaired), cadence_rebinding=sum(trial['reused'] for trial in repaired)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((cadence.FAMILY, window.windows.external.tasks.TELEMETRY), cadence.design.regimes(cadence.FAMILY),
                    range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
