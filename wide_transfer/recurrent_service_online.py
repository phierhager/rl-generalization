"""Run recurrent leases with a gain watch and pressure-matched operational assignment."""

from functools import cache
from random import Random

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_transfer import TOTAL, Watch
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.recurrent_option_learning import control, propose
from wide_transfer.recurrent_option_online import ATTEMPTS, FIT_CHARGE, PRESERVE, RENEWAL_WINDOW, RenewalInterrupted, approval
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.stream_advantage import AdvantageStream
from wide_transfer.transport_learner import CheckedTrials


ARMS = ('recurrent_options', 'service_gain_watch', 'risk_capped_service')
NO_GAIN_REQUESTS = 16
SERVICE_RISK = .05
PER_LEASE_RISK = 1. - (1. - SERVICE_RISK)**(1./ATTEMPTS)


class LeaseMonitor:
    def __init__(self, anchor, floor, gain_watch):
        self.absolute, self.relative = Watch(anchor), AdvantageStream()
        self.floor, self.gain_watch, self.zero_gain = floor, gain_watch, 0

    def alarm(self, candidate, baseline):
        self.zero_gain = self.zero_gain + 1 if candidate <= self.floor else 0
        if self.absolute.add(candidate):
            return 'return'
        if self.relative.add(candidate, baseline):
            return 'relative'
        return 'no_recent_gain' if self.gain_watch and self.zero_gain >= NO_GAIN_REQUESTS else None


@cache
def service_allocation(catalogue, arm):
    ordinary = catalogue.names.index(catalogue.ordinary)
    if arm == ARMS[-1]:
        assessment = design_roles(catalogue.mixtures[ordinary], catalogue.mixtures, catalogue.stratum_harm_upper)
        return min(OPERATIONAL, assessment.operation_cap(PER_LEASE_RISK)), assessment.modes
    return OPERATIONAL, tuple(float(index == ordinary) for index in range(len(catalogue.names)))


def service_mode(catalogue, arm, operational, probes):
    if arm == ARMS[-1] and not operational:
        return probes.choices(catalogue.names, weights=service_allocation(catalogue, arm)[1], k=1)[0]
    return catalogue.ordinary


def run(native, reference, seed, floor, score, arm):
    if arm not in ARMS:
        raise ValueError('select a registered recurrent service arm')
    supported = native.pressure_capability()
    if not permits_exploration(native.interface, floor) or supported is None:
        return dict(refused=True, spent=native.spent)

    accounting = PayoffObserver(native)
    horizon, cap = native.interface.horizon, native.interface.horizon + 1
    direct = CheckedTrials(native)
    protected = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
    reference = DeadlineController(reference)
    safe = control(reference, horizon, evidence=True)
    roles = Random(f'recurrent-online-role:{seed}')
    order = Random(f'recurrent-online-order:{seed}')
    probes = Random(f'recurrent-service-pressure:{seed}')
    operation = service_allocation(supported.catalogue, arm)[0]
    timeline, attempts, alarms = [(0, None)], [], []
    raw_losses, operating_losses, monitored, launches, modes = [], [], [], [], []
    active = renew = ready = anchor = None
    requests, repairs = 0, 0
    invalid = renewal_started = False

    def operate(policy, monitoring, contract):
        start = direct.spent
        operational = roles.random() < service_allocation(contract.catalogue, arm)[0]
        mode = service_mode(contract.catalogue, arm, operational, probes)
        native.select_pressure_mode(mode)
        try:
            _, candidate, baseline, finish = monitor_pair(protected, safe, policy, order.getrandbits(1), score, floor)
            verified = native.pressure_mode_verified(mode)
        finally:
            native.select_pressure_mode(contract.catalogue.ordinary)
        modes.append((start, mode, verified))
        monitored.append((start, finish, direct.spent, operational, candidate, baseline))
        if candidate < floor:
            raw_losses.append(finish)
            if operational:
                operating_losses.append(finish)
        if not verified:
            return 'mode_mismatch'
        if candidate < floor:
            return 'raw_loss'
        if mode == contract.catalogue.ordinary:
            return monitoring.alarm(candidate, baseline)
        return None

    while direct.spent + cap * (1 if active is None else 2) <= TOTAL:
        if active is None:
            capability = native.pressure_capability()
            invalid |= capability != supported
            minimum_slots = 3 if renew is not None else 100
            if invalid or capability is None or len(attempts) >= ATTEMPTS or TOTAL - direct.spent < minimum_slots * cap:
                checked_return(direct, reference, floor, score, False)
                continue
            start = direct.spent
            attempt_seed = f'{seed}:{len(attempts)}'
            if renew is None:
                max_fit = min(start+FIT_CHARGE, TOTAL-100*cap)
                ranked, status, fitting = propose(native, reference, capability, max_fit, attempt_seed, floor, score)
                proposed = ranked[0] if ranked and status == 'complete' else None
                kind = 'initial' if not attempts else 'repair'
            else:
                proposed, status, fitting, kind = renew, 'complete', None, 'renewal'

            if proposed is None:
                audit = dict(start=direct.spent, finish=direct.spent, status='proposal_missing' if status == 'complete' else status)
            else:
                active, audit = approval(native, protected, reference, capability, proposed, floor, score,
                                         attempt_seed, anchor-PRESERVE if renew is not None else None)
            attempts.append(dict(kind=kind, start=start, finish=direct.spent, fitted=fitting, audit=audit,
                                 proposed=proposed[1] if proposed else None, rules=proposed[2] if proposed else None,
                                 approved=active is not None))
            if active is None:
                invalid = audit['status'] == 'mode_mismatch'
                renew = None
                checked_return(direct, reference, floor, score, False)
                continue

            proposal, policy, anchor, requests = active
            monitor = LeaseMonitor(anchor, floor, arm != ARMS[0])
            contract = capability
            ready, renewal_started = None, False
            timeline.append((direct.spent, proposal[2]))
            launches.append((direct.spent, len(attempts)-1, requests))
            repairs += kind == 'repair'

        if native.pressure_capability() != contract:
            invalid = True
            alarms.append((direct.spent, 'contract'))
            timeline.append((direct.spent, None))
            active = renew = None
            continue
        if direct.spent + 2 * cap > TOTAL:
            break
        if not renewal_started and 2 <= requests <= RENEWAL_WINDOW and len(attempts) < ATTEMPTS:
            renewal_started = True
            start, service_reserve = direct.spent, requests

            def interleave(observed, planned):
                nonlocal requests
                target = min(service_reserve-1, observed*(service_reserve-1)//planned)
                while requests > service_reserve-target:
                    if native.pressure_capability() != contract:
                        raise RenewalInterrupted('contract')
                    requests -= 1
                    interrupted = operate(policy, monitor, contract)
                    if interrupted is not None:
                        raise RenewalInterrupted(interrupted)

            ready, audit = approval(native, protected, reference, contract, proposal, floor, score,
                                    f'{seed}:{len(attempts)}', anchor-PRESERVE,
                                    reserve=2*cap*service_reserve, on_trial=interleave)
            attempts.append(dict(kind='overlapping_renewal', start=start, finish=direct.spent, fitted=None,
                                 audit=audit, proposed=proposal[1], rules=proposal[2], approved=ready is not None,
                                 service_used=service_reserve-requests))
            cause = None
            if audit.get('interrupted') or audit['status'] in ('probe_loss', 'ordinary_loss', 'mode_mismatch', 'stale_gain'):
                cause = audit['status']
            if cause is None:
                continue
        else:
            cause = operate(policy, monitor, contract)
            requests -= 1

        if cause is None and requests == 0 and ready is not None:
            active, ready = ready, None
            proposal, policy, anchor, requests = active
            monitor = LeaseMonitor(anchor, floor, arm != ARMS[0])
            renewal_started = False
            launches.append((direct.spent, len(attempts)-1, requests))
            continue
        if cause is not None or requests == 0:
            if cause is not None:
                alarms.append((direct.spent, cause))
                invalid |= cause in ('mode_mismatch', 'contract')
            timeline.append((direct.spent, None))
            renew = proposal if cause is None else None
            active = None

    if direct.spent > TOTAL or native.blocked or accounting.active or accounting.incomplete:
        raise ValueError('all trials must fit the protected action, payout, and interaction envelope')
    paid = sum(item.reward < accounting.floor for item in accounting.paid)
    return dict(refused=False, spent=direct.spent, timeline=timeline, attempts=attempts, alarms=alarms, repaired=repairs,
                raw_losses=raw_losses, operational_losses=operating_losses, paid_losses=paid, monitored=monitored,
                service=launches, service_modes=modes, operation=operation, ordinary_mode=supported.catalogue.ordinary)
