"""Offer joint-reply proposals through the monitored protected portfolio."""

from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import clock_context_motion_service as motion
from wide_transfer import evidence_selected_control as evidence
from wide_transfer import public_joint_reply_archive as archive
from wide_transfer import public_joint_reply_commitments as decisions
from wide_transfer import public_joint_reply_development as replies


TAG = 'checked_joint_reply_commitments'
MOTION_FIT, ORIGINAL_FALLBACK, MEASURE = motion.fit, motion.BASE_FIT, motion.measurements
ORIGINAL_RESTORE, ORIGINAL_LOCAL_RESTORE = motion.restore, motion.restore_local
ORIGINAL_ADMITTED = motion.admitted


class Controller(decisions.Claims):
    def __init__(self, reference, commands, frame, model, table, measured):
        super().__init__(reference, commands, frame, model, lambda request, word, _: table[request][word],
                         evidence=measured)
        self.alphabets, book = model
        self.codes = frozenset(tuple(alphabet[index] for alphabet, index in zip(self.alphabets, encoded, strict=True))
                               for encoded in book)

    def recognized(self, phase, word):
        if word in self.frame.observed[phase]:
            return True
        return phase in self.slot and word in self.alphabets[self.slot[phase]]

    def start(self, observation):
        state = super().start(observation)
        return state, self.recognized(0, state[2])

    def advance(self, snapshot, action, observation):
        state, valid = snapshot
        state = super().advance(state, action, observation)
        phase = state[0][0] % self.frame.period
        usable = self.recognized(phase, state[2])
        if phase == self.frame.request:
            usable = usable and None not in state[1] and state[1] not in self.codes
        return state, valid and usable

    def action(self, snapshot, remaining, abort=False):
        state, valid = snapshot
        if not valid:
            return self.reference.action(state[0][1], remaining, abort)
        return super().action(state, remaining, abort)

    def matches(self, trial):
        words, _ = replies.path(trial)
        if any(not self.recognized(age % self.frame.period, word) for age, word in enumerate(words)):
            return False
        observed = replies.read_frame(np.asarray([words]), self.frame)
        return observed is not None and all(tuple(word) not in self.codes for word in observed[0])


def rules_for(frame, model, commands, proposal):
    policy = frame, model, commands, tuple(tuple(map(int, row)) for row in proposal)
    return (((TAG, 'joint_reply', policy), ()),)


def controller(reference, rules, evidence):
    (_, _, (frame, model, commands, table)), _ = rules[0]
    return replies.DeadlineController(Controller(reference, commands, frame, model, table, evidence))


def restore(reference, horizon, rules, *, evidence=False):
    return (controller(reference, rules, evidence) if rules[0][0][0] == TAG
            else ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence))


def restore_local(reference, horizon, rules, *, evidence=False):
    return (controller(reference, rules, evidence) if rules[0][0][0] == TAG
            else ORIGINAL_LOCAL_RESTORE(reference, horizon, rules, evidence=evidence))


def discover(world, reference, capability, cutoff, seed, current, *, backoff, quick):
    if current:
        frame, model, proposed, checked = archive.preserved(world, reference, capability, cutoff, seed, current,
                                                            backoff=backoff, quick=quick)
        if proposed is not None or checked['status'] == 'unverified_protected_evidence':
            return frame, model, proposed, checked, True
    frame, model, seen = replies.fit(world, reference, capability, seed, cutoff)
    proposed, checked = (decisions.fit(world, reference, capability, frame, model, cutoff, seed,
                                        adaptive=True, prefer_displacement=True) if model else (None, seen))
    return frame, model, proposed, checked, False


def fit(self, world, reference, capability, deadline, seed, floor, score, *, use_archive=True, backoff=True, quick=False):
    current = getattr(self, 'joint_reply_archive', None) if use_archive else None
    observed = []

    def record_measurement(records):
        sample = MEASURE(records)
        if sample is not None:
            observed.append(sample[0])
        return sample

    def fallback(learner, native, baseline, cap, end, stream, retreat, scorer, *, inherited=ORIGINAL_FALLBACK):
        period = replies.period_of_anchor(observed[0]) if observed else None
        if self.renewal.failed or (current is None and (period is None or period > 64)):
            return inherited(learner, native, baseline, cap, end, stream, retreat, scorer)
        start, batches = native.spent, []
        reserve = motion.previous.existing.REPAIR_CHALLENGES * (len(cap.catalogue.names) - 1) * (native.interface.horizon + 1)
        trial_class = evidence.Trials

        def track(*args, **kwargs):
            trials = trial_class(*args, **kwargs)
            batches.append(trials)
            return trials

        with (patch.object(evidence, 'Trials', track), patch.object(native, 'discovery_scope', True)):
            frame, model, proposed, checked, repaired = discover(native, baseline, cap, end - reserve, stream, current,
                                                                  backoff=backoff, quick=quick)
        logged = tuple(receipt for batch in batches for receipt in batch.receipts)
        if native.spent - start != sum(receipt[2] for receipt in logged):
            raise ValueError('meter every protected joint reply query')
        info = dict(start=start, source=logged, fit_charge=native.spent-start, route=TAG,
                    joint_reply=checked['status'], joint_reply_reused=repaired,
                    joint_reply_hypotheses=checked.get('hypotheses'), joint_reply_expanded=checked.get('expanded'))
        if any(not batch.clean for batch in batches):
            return (), 'mode_mismatch', info
        if proposed is not None:
            commands = tuple(sorted(set(cap.allowed_commands) - {baseline.fallback}))
            candidate = rules_for(frame, model, commands, proposed)
            info['structured_candidate'] = TAG
            decline = motion.previous.existing.repair_challenge(native, baseline, cap, end, stream, retreat, scorer, info)
            if decline is not None:
                if decline == 'command_pair_pressure_loss':
                    self.renewal.fault_seen = True
                return (), 'mode_mismatch' if decline == 'mode_mismatch' else 'complete', dict(info, route=decline)
            return evidence.proposal(candidate), 'complete', info
        result, status, prior = inherited(learner, native, baseline, cap, end, stream, retreat, scorer)
        combined = logged + tuple(prior['source'])
        if native.spent - start != sum(receipt[2] for receipt in combined):
            raise ValueError('joint reply fallback must account for both protected queries')
        return result, status, dict(prior, start=start, source=combined, fit_charge=native.spent-start,
                                    joint_reply=checked['status'])

    if current is not None and quick:
        return fallback(self, world, reference, capability, deadline, seed, floor, score, inherited=MOTION_FIT)
    with patch.multiple(motion, BASE_FIT=fallback, measurements=record_measurement):
        return MOTION_FIT(self, world, reference, capability, deadline, seed, floor, score)


def admitted(self, candidate, proof, ordinary, floor):
    ORIGINAL_ADMITTED(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] == TAG:
        (_, _, (frame, model, commands, table)), _ = candidate[2][0]
        raw = [value for mode, value, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
        self.joint_reply_archive = archive.Archive(frame, model, commands, table, mean(raw) - floor)


class Renewal(motion.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reply_misses = 0

    def pair_wrapper(self, pair):
        previous = super().pair_wrapper(pair)

        def collect(native, checked, baseline, candidate, mode, order, score, floor):
            start, new = self.world.spent, candidate is not self.last
            result = previous(native, checked, baseline, candidate, mode, order, score, floor)
            policy = getattr(candidate, 'base', None)
            if isinstance(policy, Controller):
                if new:
                    self.last, self.through, self.reply_misses = candidate, start, 0
                self.active = checked, candidate, score
                trial, _, reference, _, receipts = result
                if self.motion_watch and trial and reference and mode == self.capability.catalogue.ordinary:
                    if all(valid for _, valid in receipts):
                        self.reply_misses = 0 if policy.matches(trial) else self.reply_misses + 1
            return result

        return collect

    def watch_type(self, watch):
        previous, monitor = super().watch_type(watch), self

        class Watch(previous):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and monitor.reply_misses >= 2:
                    monitor.reply_misses = 0
                    return 'joint_reply_structure_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), Controller):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)
