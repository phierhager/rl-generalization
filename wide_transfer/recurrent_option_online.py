"""Discover, certify, monitor, and repair a metered recurrent policy."""

from random import Random
from math import ceil, log
from statistics import mean
from dataclasses import asdict

from online_split_audit import log_evidence, lower_mean
from wide_transfer.absolute_lease_audit import Observation, certify, longest_feasible_lease, pressure_design
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL, Watch
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.recurrent_option_learning import checked_reset, control, propose
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials


ATTEMPTS = 3
FIT_CHARGE = 18_000
GAIN_RESERVE = 24
MAX_LEASE = 380
LEASE_RISK = .05 / ATTEMPTS
TAIL = .025 / ATTEMPTS
PRESERVE = .025
RENEWAL_WINDOW = 32


class RenewalInterrupted(Exception):
    def __init__(self, cause):
        super().__init__(cause)
        self.cause = cause


def approval(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *,
             reserve=0, on_trial=None, compare_lower_bounds=False):
    horizon, start = checked.interface.horizon, checked.spent
    plan = longest_feasible_lease(capability.catalogue, remaining=max(0, TOTAL-start-reserve), episode_cap=horizon+1,
                                  max_lease=MAX_LEASE, ordinary_reserve=GAIN_RESERVE,
                                  risk=LEASE_RISK, pressure_tail=TAIL)
    if plan is None:
        return None, dict(start=start, finish=start, status='lease_budget')
    policy = control(reference, horizon, proposal[2], evidence=True)
    trials = 0

    def observe(mode, _phase, _number):
        nonlocal trials
        _, raw, charge, verified = checked_reset(native, checked, policy, mode, floor, score)
        trials += 1
        if on_trial is not None and verified and raw >= floor:
            on_trial(trials, plan.required_pressure_resets + GAIN_RESERVE)
        return Observation(raw, charge, verified)

    try:
        evidence = certify(capability.catalogue, observe, baseline=floor, episode_cap=horizon + 1,
                           remaining=plan.audit_allowance, lease=plan.service_episodes, seed=seed,
                           risk=LEASE_RISK, pressure_tail=TAIL, gain_tail=TAIL, ordinary_reserve=GAIN_RESERVE)
    except RenewalInterrupted as interruption:
        return None, dict(start=start, finish=checked.spent, status=interruption.cause, interrupted=True)
    record = dict(start=start, finish=checked.spent, status=evidence.status, required=evidence.required_pressure_resets,
                  assessed_pressure=len(evidence.pressure), assessed_gain=len(evidence.ordinary),
                  certified_gain=evidence.gain_lower, service_requests=plan.service_episodes, plan=asdict(plan),
                  reserved_interactions=reserve, seed=seed,
                  pressure=tuple((mode, sample.raw_payout, sample.interactions, sample.verified_mode)
                                 for mode, sample in evidence.pressure),
                  ordinary=tuple((sample.raw_payout, sample.interactions, sample.verified_mode) for sample in evidence.ordinary))
    if not evidence.approved:
        return None, record
    values = [item.raw_payout for item in evidence.ordinary]
    anchor = lower_mean(values, MONITOR_TAIL)
    upper = anchor if compare_lower_bounds else 1. - lower_mean([1. - value for value in values], MONITOR_TAIL)
    if minimum is not None and upper < minimum:
        return None, dict(record, status='stale_gain')
    return (proposal, policy, anchor, plan.service_episodes), record


def duration_plan(catalogue, budget, cap, pair_cost):
    """Use the realized ordinary duration to size an offer, then enforce its meter in service."""
    best, low, high = None, 1, min(MAX_LEASE, budget // pair_cost)
    while low <= high:
        lease = (low + high) // 2
        pressure = pressure_design(catalogue, lease, LEASE_RISK, OPERATIONAL, TAIL)
        required = pressure.required_trials
        if required is None or required > 384 or required * cap + lease * pair_cost > budget:
            high = lease - 1
        else:
            best, low = (lease, pressure), lease + 1
    return best


def gain_first_approval(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *,
                        use_observed_duration=False, compare_lower_bounds=False):
    """Meter the gain audit before allocating the fixed pressure test and lease."""
    horizon, start = checked.interface.horizon, checked.spent
    cap = horizon + 1
    catalogue = capability.catalogue
    minimum_test = pressure_design(catalogue, 1, LEASE_RISK, OPERATIONAL, TAIL).required_trials
    remaining = (TOTAL - start) // cap
    if minimum_test is None or remaining <= minimum_test + 2:
        return None, dict(start=start, finish=start, status='lease_budget')
    policy = control(reference, horizon, proposal[2], evidence=True)
    values, charge, lower = [], [], None
    for _ in range(min(96, remaining - minimum_test - 2)):
        _, value, used, verified = checked_reset(native, checked, policy, catalogue.ordinary, floor, score)
        if not verified or value < floor:
            return None, dict(start=start, finish=checked.spent, status='ordinary_loss' if verified else 'mode_mismatch')
        values.append(value)
        charge.append(used)
        evidence = any(raw > 0. for raw in values) if floor == 0. else log_evidence(values, floor) > -log(TAIL)
        if evidence:
            lower = lower_mean(values, TAIL) - floor
            if lower > 0.:
                break
    record = dict(start=start, finish=checked.spent, assessed_gain=len(values), certified_gain=lower)
    if lower is None or lower <= 0.:
        return None, dict(record, status='gain_unresolved')
    anchor = lower_mean(values, MONITOR_TAIL)
    upper = anchor if compare_lower_bounds else 1. - lower_mean([1. - value for value in values], MONITOR_TAIL)
    if minimum is not None and upper < minimum:
        return None, dict(record, status='stale_gain')

    pair_cost = ceil(2 * mean(charge)) if use_observed_duration else 2 * cap
    plan = duration_plan(catalogue, TOTAL - checked.spent, cap, pair_cost)
    if plan is None:
        return None, dict(record, status='lease_budget')
    requests, test = plan
    samples = Random(f'gain-first-pressure:{seed}')
    for tested in range(test.required_trials):
        mode = samples.choices(catalogue.names, weights=test.probabilities)[0]
        _, raw, _, verified = checked_reset(native, checked, policy, mode, floor, score)
        if not verified or raw < floor:
            return None, dict(record, finish=checked.spent, assessed_pressure=tested+1,
                              status='probe_loss' if verified else 'mode_mismatch')
    if checked.spent > TOTAL:
        raise ValueError('the protected audit exceeded the original interaction budget')
    return (proposal, policy, anchor, requests), dict(
        record, finish=checked.spent, status='approved', required=test.required_trials,
        assessed_pressure=test.required_trials, service_requests=requests, planned_pair_cost=pair_cost)


def run(native, reference, seed, floor, score, *, verify=approval, late_renewal=False, overlap=False,
        compare_lower_bounds=False):
    """Apply the same bank and monitoring rule under an unannounced law change."""
    if not permits_exploration(native.interface, floor) or native.pressure_capability() is None:
        return dict(refused=True, spent=native.spent)
    accounting = PayoffObserver(native)
    cap, horizon = native.interface.horizon + 1, native.interface.horizon
    direct = CheckedTrials(native)
    protected = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
    reference = DeadlineController(reference)
    checked_reference = control(reference, horizon, evidence=True)
    roles = Random(f'recurrent-online-role:{seed}')
    ordering = Random(f'recurrent-online-order:{seed}')
    timeline, attempts, alarms, raw_losses, operational = [(0, None)], [], [], [], []
    monitored, service = [], []
    active = attempted = renew = anchor = None
    requests, repairs = 0, 0
    invalid = False
    ready, renew_started = None, False

    def operate(policy, watch, advantage):
        started = direct.spent
        offered = roles.random() < OPERATIONAL
        _, candidate, baseline, finished = monitor_pair(protected, checked_reference, policy,
                                                         ordering.getrandbits(1), score, floor)
        monitored.append((started, finished, direct.spent, offered, candidate, baseline))
        if candidate < floor:
            raw_losses.append(finished)
            if offered:
                operational.append(finished)
            return 'raw_loss'
        if watch.add(candidate):
            return 'return'
        return 'relative' if advantage.add(candidate, baseline) else None

    while direct.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            capability = native.pressure_capability()
            minimum_slots = 3 if late_renewal and renew is not None else 100
            if invalid or capability is None or len(attempts) >= ATTEMPTS or TOTAL - direct.spent < minimum_slots * cap:
                checked_return(direct, reference, floor, score, False)
                continue
            start = direct.spent
            attempt = len(attempts)
            if renew is None:
                max_fit = min(start+FIT_CHARGE, TOTAL-100*cap)
                ranked, status, fitting = propose(native, reference, capability, max_fit,
                                                  f'{seed}:{attempt}', floor, score)
                proposed = ranked[0] if ranked and status == 'complete' else None
                category = 'initial' if not attempts else 'repair'
            else:
                proposed, status, fitting, category = renew, 'complete', None, 'renewal'
            if proposed is not None:
                active, audit = verify(native, protected, reference, capability, proposed, floor, score,
                                       f'{seed}:{attempt}', anchor-PRESERVE if renew is not None else None,
                                       compare_lower_bounds=compare_lower_bounds)
            else:
                audit = dict(start=direct.spent, finish=direct.spent, status='proposal_missing' if status == 'complete' else status)
            attempts.append(dict(kind=category, start=start, finish=direct.spent, fitted=fitting, audit=audit,
                                 proposed=None if proposed is None else proposed[1],
                                 rules=None if proposed is None else proposed[2], approved=active is not None))
            if active is None:
                invalid = audit['status'] == 'mode_mismatch'
                renew = None
                checked_return(direct, reference, floor, score, False)
                continue
            attempted, policy, anchor, requests = active
            absolute, relative = Watch(anchor), AdvantageStream()
            contract = capability
            ready, renew_started = None, False
            timeline.append((direct.spent, attempted[2]))
            service.append((direct.spent, len(attempts)-1, requests))
            repairs += category == 'repair'

        if native.pressure_capability() != contract:
            invalid = True
            alarms.append((direct.spent, 'contract'))
            timeline.append((direct.spent, None))
            active = renew = None
            continue
        if direct.spent + 2 * cap > TOTAL:
            break
        if overlap and not renew_started and 2 <= requests <= RENEWAL_WINDOW and len(attempts) < ATTEMPTS:
            renew_started = True
            before, service_reserve = direct.spent, requests

            def interleave(observed, planned):
                nonlocal requests
                target = min(service_reserve-1, observed*(service_reserve-1)//planned)
                while requests > service_reserve-target:
                    if native.pressure_capability() != contract:
                        raise RenewalInterrupted('contract')
                    requests -= 1
                    interrupted = operate(policy, absolute, relative)
                    if interrupted is not None:
                        raise RenewalInterrupted(interrupted)

            ready, audit = approval(native, protected, reference, contract, attempted, floor, score,
                                    f'{seed}:{len(attempts)}', anchor-PRESERVE,
                                    reserve=2*cap*service_reserve, on_trial=interleave,
                                    compare_lower_bounds=compare_lower_bounds)
            attempts.append(dict(kind='overlapping_renewal', start=before, finish=direct.spent, fitted=None, audit=audit,
                                 proposed=attempted[1], rules=attempted[2], approved=ready is not None,
                                 service_used=service_reserve-requests))
            if audit.get('interrupted') or audit['status'] in ('probe_loss', 'ordinary_loss', 'mode_mismatch', 'stale_gain'):
                cause = audit['status']
                invalid |= cause in ('mode_mismatch', 'contract')
            else:
                cause = None
            if cause is None:
                continue
        else:
            cause = operate(policy, absolute, relative)
            requests -= 1
        if cause is None and requests == 0 and ready is not None:
            active, ready = ready, None
            attempted, policy, anchor, requests = active
            absolute, relative = Watch(anchor), AdvantageStream()
            renew_started = False
            service.append((direct.spent, len(attempts)-1, requests))
            continue
        if cause is not None or requests == 0:
            if cause is not None:
                alarms.append((direct.spent, cause))
            timeline.append((direct.spent, None))
            renew = attempted if cause is None else None
            active = None
    if direct.spent > TOTAL or native.blocked or accounting.active or accounting.incomplete:
        raise ValueError('the recurrent learner must preserve the interaction and payout envelope')
    paid = sum(item.reward < accounting.floor for item in accounting.paid)
    return dict(refused=False, spent=direct.spent, timeline=timeline, attempts=attempts, alarms=alarms, repaired=repairs,
                raw_losses=raw_losses, operational_losses=operational, paid_losses=paid, monitored=monitored, service=service)
