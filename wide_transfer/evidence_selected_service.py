"""Operate a certified policy, observe its gain and retire invalid evidence."""

from unittest.mock import patch

from wide_transfer import checked_transition_watch as transitions
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import live_terminal_repair_study as live
from wide_transfer import paired_gain_watch as ranks
from wide_transfer.exploration_gate_development import permits_exploration


FIT_CHARGE = 22528
CALIBRATION, BLOCK, LOOKS = 16, 6, 128
STATIONARY_TAIL, PRACTICAL_MARGIN = .01, .05
service, admission = live.service, live.admission


def clock_gain(history, changed, final, width):
    value = sum((candidate - baseline) * (end - start)
                for start, _, end, operated, candidate, baseline in history['monitored']
                if changed <= start <= end <= final and operated and baseline is not None)
    return value / ((final - changed) * width)


def run(world, reference, seed, floor, score, *, repair, use_censored):
    capability = world.pressure_capability()
    if (capability is None or not permits_exploration(world.interface, floor) or not hasattr(world, 'discovery_scope')
            or not discovery.base.scope.available_scope(capability.catalogue)):
        return dict(refused=True, spent=world.spent)

    learner = discovery.Learner(repair, use_censored=use_censored)
    cap, ordinary = world.interface.horizon + 1, capability.catalogue.ordinary
    original_watch, original_pair = service.LeaseMonitor, service.authenticated_pair
    tracked, current_model, conflicting = [], None, False
    checked_directions, contradicted_states = 0, 0

    class Watch:
        def __init__(self, anchor, floor, enabled):
            self.original = original_watch(anchor, floor, enabled)
            self.relative = ranks.PairedGainWatch(f'{seed}:service-lease:{len(tracked)}', CALIBRATION, BLOCK,
                                                  PRACTICAL_MARGIN * (1. - floor), STATIONARY_TAIL, LOOKS)
            tracked.append(self.relative)

        def alarm(self, candidate, baseline):
            cause = self.original.alarm(candidate, baseline)
            if cause is not None:
                return cause
            if conflicting:
                return 'checked_successor_changed'
            if self.relative.observe(candidate, baseline):
                return 'paired_gain_drop'
            return None

    def compare(native, checked, baseline, candidate, mode, order, scorer, retreat):
        nonlocal conflicting, checked_directions, contradicted_states
        observation = original_pair(native, checked, baseline, candidate, mode, order, scorer, retreat)
        trial, value, reference_value, _, receipts = observation
        conflicting = False
        if (current_model is not None and trial is not None and reference_value is not None and value >= floor
                and mode == ordinary and all(verified for _, verified in receipts)):
            tested, conflicts = transitions.check_trial(trial, current_model)
            checked_directions += tested
            contradicted_states += conflicts
            conflicting = conflicts >= 2
        return observation

    def certify(native, checked, baseline, capabilities, proposal, retreat, scorer, current_seed, *, reset):
        nonlocal current_model
        ticket, audit = admission.short_admission(native, checked, baseline, capabilities, proposal, retreat,
                                                   scorer, current_seed, reset=reset)
        admission.verify_admission(audit, capabilities, retreat, cap, current_seed)
        if ticket is not None:
            learner.admitted(proposal, audit, ordinary, retreat)
            current_model = transitions.effect_model(proposal[2]) if repair else None
        return ticket, audit

    monitors = dict(LeaseMonitor=Watch, authenticated_pair=compare) if repair else {}
    with (patch.multiple(service, short_admission=certify, FIT_CHARGE=FIT_CHARGE, **monitors),
          patch.multiple(admission.admission, RESET_REPEATS=live.STRESS, control=discovery.restore)):
        receipt = service.run(world, reference, seed, floor, score, repair, build=learner.fit,
                              entry_reset=live.authenticated_reset, limits=live.RETAINED_LEASE_RISKS, after_loss=False)

    for attempt in receipt.get('attempts', ()):
        fit = attempt['fitted']
        evidence = fit['source']
        if (fit['start'] != attempt['start'] or fit['fit_charge'] != sum(row[2] for row in evidence)
                or any(not 1 <= row[2] <= cap for row in evidence)):
            raise ValueError('the declared discovery charge differs from its authenticated interactions')
        if attempt['approved'] and (not all(raw >= floor and verified for _, raw, _, verified in evidence)
                                    or attempt['finish'] != attempt['audit']['finish']):
            raise ValueError('release requires verified fitting and a fresh completed audit')
    if world.discovery_scope or any(getattr(world, 'discovery_strata', ())):
        raise ValueError('the neutral scope must end before audits or operation')
    return dict(receipt, evidence_watch=dict(checked=checked_directions, conflicts=contradicted_states,
                                            leases=tuple((len(watch.calibration), watch.looks) for watch in tracked)))
