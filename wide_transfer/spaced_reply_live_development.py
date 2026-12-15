"""Test live rechecking and rebinding of independently timed delayed replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_joint_reply_external as design
from wide_transfer import delayed_joint_reply_portfolio as portfolio
from wide_transfer import public_joint_reply_live_service as inherited
from wide_transfer import spaced_reply_goal_development as goals


discovery = goals.discovery
motion, evidence = inherited.motion, inherited.evidence
BASE_FIT, BASE_MEASURE = motion.fit, motion.measurements
TAG, RECHECK_RESETS, TARGET_CHECKS = goals.TAG, 8, 6
NAMESPACE = 'disclosed-spaced-reply-live-development'


def recheck(trials, reference, archive):
    (_, _, (old, cycles, table)), _ = archive[0][0]
    passive = discovery.replies.gather(trials, reference, discovery.replies.REFERENCE_RESETS, 'reply_archive_clock')
    frame = discovery.passive_roles(passive[0]) if passive is not None else None
    if frame is None or (frame[0], frame[2]) != (old.period, old.cue) or len(frame[1][old.cue]) != 2:
        return None, ()
    actor = discovery.AssignedProbe(reference, old.period)
    schedules = ((old.pulses,) * cycles,) * RECHECK_RESETS
    guarded = discovery.collect(trials, actor, schedules, frame[1], 'reply_archive_intervention')
    if guarded is None:
        return None, ()
    hits, values = discovery.verify_pair(dict(zip(old.pulses, old.windows, strict=True)), old.pulses, guarded)
    if hits != RECHECK_RESETS * cycles or len(values) != 9:
        return None, ()
    alphabet = tuple(tuple(sorted(set(column))) for column in zip(*values, strict=True))
    if tuple(map(len, alphabet)) != (3, 3):
        return None, ()
    current = replace(old, observed=frame[1], alphabets=alphabet)
    if current != old or trials.available() < TARGET_CHECKS:
        return current, ()
    candidate = goals.restore(reference, trials.span - 1, archive[0], evidence=True)
    checked = trials.gather(candidate, TARGET_CHECKS, 'reply_archive_goal_recheck')
    retained = len(checked) == TARGET_CHECKS and mean(payoff for _, payoff in checked) - trials.floor >= .8 * archive[1]
    return current, archive[0] if retained else ()


def candidate(trials, reference, capability, archive, seed):
    layout, rules = recheck(trials, reference, archive) if archive else (None, ())
    if rules:
        return rules, 'rechecked_policy', True, 0
    reused = layout is not None
    if not layout and trials.clean:
        layout, report = discovery.investigate(trials, reference, capability, f'{seed}:isolated')
        if not layout:
            return (), report['status'], False, 0
    if not layout or not trials.clean:
        return (), 'unverified_reply_evidence', reused, 0
    rules, proof = goals.fit(trials, reference, layout, trials.world.interface.horizon // layout.period,
                            f'{seed}:objective', adaptive=True)
    return rules, proof['goal'], reused, proof['queries']


def fit(self, world, reference, capability, deadline, seed, floor, score, *, reuse):
    archive = getattr(self, 'spaced_reply_archive', None) if reuse else None
    measurements = []

    def capture(records):
        sample = BASE_MEASURE(records)
        if sample is not None:
            measurements.append(sample[0])
        return sample

    def fallback(learner, native, baseline, cap, end, stream, anchor, metric, *, previous=motion.BASE_FIT):
        period = discovery.clock.complete_cycle_period(measurements[0]) if measurements else None
        if self.renewal.failed or (archive is None and (period is None or not 4 <= period <= 64)):
            return previous(learner, native, baseline, cap, end, stream, anchor, metric)
        start = native.spent
        challenge = motion.previous.existing
        reserve = challenge.REPAIR_CHALLENGES * (len(cap.catalogue.names) - 1) * (native.interface.horizon + 1)
        trials = evidence.Trials(native, cap, end - reserve, anchor, metric)
        with patch.object(native, 'discovery_scope', True):
            proposed, status, reused, queries = candidate(trials, baseline, cap, archive, stream)
        receipt = tuple(trials.receipts)
        charged = native.spent - start
        if charged != sum(record[2] for record in receipt):
            raise ValueError('account for every reply discovery and repair query')
        info = dict(start=start, source=receipt, fit_charge=charged, route=TAG, joint_reply=status,
                    joint_reply_reused=reused, joint_reply_hypotheses=queries)
        if not trials.clean:
            return (), 'mode_mismatch', info
        if proposed:
            info['structured_candidate'] = TAG
            refusal = challenge.repair_challenge(native, baseline, cap, end, stream, anchor, metric, info)
            if refusal:
                if refusal == 'command_pair_pressure_loss':
                    self.renewal.fault_seen = True
                return (), 'mode_mismatch' if refusal == 'mode_mismatch' else 'complete', dict(info, route=refusal)
            return evidence.proposal(proposed), 'complete', info
        result, terminal, prior = previous(learner, native, baseline, cap, end, stream, anchor, metric)
        combined = receipt + tuple(prior['source'])
        if native.spent - start != sum(record[2] for record in combined):
            raise ValueError('the fallback must retain the complete charged history')
        return result, terminal, dict(prior, start=start, source=combined, fit_charge=native.spent-start,
                                      joint_reply=status, joint_reply_reused=reused)

    if archive is not None:
        return fallback(self, world, reference, capability, deadline, seed, floor, score, previous=BASE_FIT)
    with patch.multiple(motion, BASE_FIT=fallback, measurements=capture):
        return BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)


BASE_RESTORE, BASE_LOCAL, BASE_ADMITTED = inherited.restore, inherited.restore_local, inherited.admitted


def restore(reference, horizon, rules, *, evidence=False):
    return (goals.restore(reference, horizon, rules, evidence=evidence) if rules[0][0][0] == TAG
            else BASE_RESTORE(reference, horizon, rules, evidence=evidence))


def restore_local(reference, horizon, rules, *, evidence=False):
    return (goals.restore(reference, horizon, rules, evidence=evidence) if rules[0][0][0] == TAG
            else BASE_LOCAL(reference, horizon, rules, evidence=evidence))


def admitted(self, candidate, proof, ordinary, floor):
    BASE_ADMITTED(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] == TAG:
        raw = [value for mode, value, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
        self.spaced_reply_archive = candidate[2], mean(raw) - floor


def matches(controller, trial):
    layout = controller.layout
    words, _ = discovery.replies.path(trial)
    waves = discovery.replies.blocks(np.asarray([words]), layout.period)[0]
    if len(waves) != controller.cycles:
        return False
    novel = discovery.replies.novel(waves, layout.observed)
    windows = dict(zip(layout.pulses, layout.windows, strict=True))
    observed = [tuple(tuple((phase, int(row[phase])) for phase in np.flatnonzero(mask))
                      for row, mask in zip(waves, novel, strict=True))]
    hits, values = discovery.verify_pair(windows, layout.pulses, observed)
    return hits == controller.cycles and all(all(value in alphabet for value, alphabet in zip(word, layout.alphabets))
                                            for word in values)


class Renewal(inherited.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spaced_reply_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = parent(native, checked, baseline, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, goals.Commitment):
                if changed:
                    self.last, self.through, self.spaced_reply_misses = policy, start, 0
                self.active = checked, policy, score
                trial, _, reference, _, receipts = result
                if (self.motion_watch and trial and reference and mode == self.capability.catalogue.ordinary
                        and all(valid for _, valid in receipts)):
                    self.spaced_reply_misses = 0 if matches(controller, trial) else self.spaced_reply_misses + 1
            return result

        return collect

    def watch_type(self, watch):
        parent, monitor = super().watch_type(watch), self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and monitor.spaced_reply_misses >= 2:
                    monitor.spaced_reply_misses = 0
                    return 'spaced_reply_evidence_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), goals.Commitment):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def case(identity):
    law, draw = identity
    family = discovery.LATENT
    results = []
    for name, reuse in (('cold_spaced', False), ('rechecked_spaced', True)):
        def selected_fit(*args):
            return fit(*args, reuse=reuse)

        with (patch.multiple(inherited, restore=restore, restore_local=restore_local, admitted=admitted, Renewal=Renewal),
              patch.object(portfolio, 'fit_joint_reply', selected_fit)):
            row = portfolio.case(design, (family, law, draw), delayed_motion=True, joint_replies=True, namespace=NAMESPACE)
        outcome = row['arms'][portfolio.live.PRIMARY]
        approvals = [fit for fit in outcome['trials'] if fit['approval'] and fit['route'] == TAG]
        repair = next((fit for fit in approvals if row['switch'] <= fit['start']), None)
        alarm = next(((at, reason) for at, reason in outcome['alarms'] if at >= row['switch']), None)
        results.append(dict(law=law, draw=draw, arm=name, switch=row['switch'],
                            initial=any(fit['finish'] <= row['switch'] for fit in approvals),
                            repaired=repair is not None, reused=bool(repair and repair['joint_reply_reused']),
                            early_limit=row['clocks']['early'] - row['switch'],
                            early_active=outcome['scores']['early']['active'],
                            final_active=outcome['scores']['final']['active'],
                            detection_delay=alarm[0]-row['switch'] if alarm else None,
                            detection_cause=alarm[1] if alarm else None,
                            repair_delay=repair['finish']-row['switch'] if repair else None,
                            repair_fit=repair['fit_charge'] if repair else None,
                            repair_audit=repair['audit_charge'] if repair else None,
                            repaired_by_early=bool(repair and repair['finish'] <= row['clocks']['early']),
                            cumulative=outcome['cumulative_gain'],
                            alarms=len(outcome['alarms']), raw_loss=outcome['any_raw_loss'],
                            paid_loss=outcome['paid_loss'], scope_failure=outcome['scope_failure'],
                            **{phase: value['gain'] for phase, value in outcome['scores'].items()}))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=8, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(goals.LAWS, range(args.first_draw, args.first_draw + args.draws)))
                                for row in batch])
