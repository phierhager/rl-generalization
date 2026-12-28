"""Compose completion proposals with the existing authenticated release and repair policy."""

from unittest.mock import patch

from wide_transfer import checked_motion_reply_service as inherited
from wide_transfer import checked_reply_composition_service as replies
from wide_transfer import live_checked_completion as completion
from wide_transfer import observed_dynamics_service as existing


PREVIOUS_DISCOVERY = existing.Learner.discover
PREVIOUS_FIT = existing.Learner.fit
PREVIOUS_ADMISSION = existing.Learner.admitted
PREVIOUS_LOCAL_RESTORE = existing.restore


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == completion.TAG:
        return completion.restore(reference, horizon, rules, evidence=evidence)
    return inherited.restore(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == completion.TAG:
        return completion.restore(reference, horizon, rules, evidence=evidence)
    return PREVIOUS_LOCAL_RESTORE(reference, horizon, rules, evidence=evidence)


def discover(self, trials, reference, commands, idle, seed, archive):
    if archive and archive[0][0][0] != completion.TAG:
        return PREVIOUS_DISCOVERY(self, trials, reference, commands, idle, seed, archive)
    if archive:
        retained = completion.recheck(trials, reference, archive, commands)
        if retained:
            return retained, dict(graph=False, graph_archive='completion_recheck', graph_tested=1,
                                  structured_candidate=completion.TAG, completion_status='retained')
    old_count = len(trials.receipts)
    rules, reason = completion.nominate(trials, reference, commands, idle, seed)
    if rules or not trials.clean:
        return rules, dict(graph=False, graph_archive=None, graph_tested=bool(trials.receipts[old_count:]),
                           structured_candidate=completion.TAG if rules else None, completion_status=reason)
    proposal, evidence = PREVIOUS_DISCOVERY(self, trials, reference, commands, idle, seed, None)
    return proposal, dict(evidence, completion_status=reason)


def admitted(self, candidate, proof, ordinary, floor):
    PREVIOUS_ADMISSION(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] == completion.TAG:
        self.graph_archive = candidate[2]


def fit(self, world, reference, capability, deadline, seed, floor, score):
    proposals, status, details = PREVIOUS_FIT(self, world, reference, capability, deadline, seed, floor, score)
    if proposals and proposals[0][2][0][0][0] == completion.TAG:
        details['route'] = completion.TAG
        if self.challenge_repair:
            decline = existing.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
            if decline is not None:
                details['route'] = decline
                if decline == 'command_pair_pressure_loss':
                    self.renewal.fault_seen = True
                return (), 'mode_mismatch' if decline == 'mode_mismatch' else 'complete', details
    return proposals, status, details


class Renewal(existing.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completion_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, baseline, policy, mode, order, score, floor):
            controller = getattr(policy, 'base', None)
            start, changed = self.world.spent, policy is not self.last
            outcome = parent(native, checked, baseline, policy, mode, order, score, floor)
            if isinstance(controller, completion.Program):
                if changed:
                    self.last, self.through, self.completion_misses = policy, start, 0
                self.active = checked, policy, score
                trial, _, reference, _, receipts = outcome
                if (self.motion_watch and trial is not None and reference is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    self.completion_misses = 0 if completion.matches(controller, trial) else self.completion_misses + 1
            return outcome

        return collect

    def watch_type(self, watch):
        parent, monitor = super().watch_type(watch), self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if monitor.completion_misses >= 2:
                    monitor.completion_misses = 0
                    return 'checked_completion_changed'
                return None

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), completion.Program):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def run(*args, **kwargs):
    with (patch.multiple(existing.Learner, discover=discover, admitted=admitted, fit=fit),
          patch.object(replies, 'BASE_DISCOVERY', discover),
          patch.multiple(existing, restore=restore_local, Renewal=Renewal)):
        return inherited.run(*args, **kwargs)
