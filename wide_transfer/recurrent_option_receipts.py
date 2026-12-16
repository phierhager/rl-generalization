"""Independently verify chronological recurrent lease and loss receipts."""

from dataclasses import asdict
from random import Random

from wide_transfer.absolute_lease_audit import Observation, certify, longest_feasible_lease
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS, GAIN_RESERVE, LEASE_RISK, MAX_LEASE, TAIL


def verify_audit(record, capability, floor, cap):
    if 'plan' not in record:
        if record['status'] == 'approved':
            raise ValueError('service requires a reproducible whole-policy proof')
        return
    audited = record['pressure'], record['ordinary']
    reserve = record['reserved_interactions']
    plan = longest_feasible_lease(capability.catalogue, remaining=max(0, TOTAL-record['start']-reserve), episode_cap=cap,
                                  max_lease=MAX_LEASE, ordinary_reserve=GAIN_RESERVE, risk=LEASE_RISK, pressure_tail=TAIL)
    if plan is None or asdict(plan) != record['plan'] or plan.service_episodes != record['service_requests']:
        raise ValueError('an approved lease needs the original protected audit and service meter')
    streams = list(map(iter, audited))

    def observe(mode, phase, _number):
        item = next(streams[phase == 'ordinary'], None)
        if item is None:
            raise ValueError('an audit omitted a protected observation')
        if phase == 'pressure':
            actual, *item = item
            if actual != mode:
                raise ValueError('the protected mode allocation did not reproduce')
        return Observation(*item)

    proof = certify(capability.catalogue, observe, baseline=floor, episode_cap=cap, remaining=plan.audit_allowance,
                    lease=plan.service_episodes, seed=record['seed'], risk=LEASE_RISK, pressure_tail=TAIL,
                    gain_tail=TAIL, ordinary_reserve=GAIN_RESERVE)
    expected = 'approved' if record['status'] == 'stale_gain' else record['status']
    if (proof.status != expected or proof.gain_lower != record['certified_gain'] or proof.required_pressure_resets != record['required']
            or len(proof.pressure) != record['assessed_pressure'] or len(proof.ordinary) != record['assessed_gain']
            or proof.interactions > record['finish'] - record['start'] or any(next(stream, None) is not None for stream in streams)):
        raise ValueError('the entire pressure and gain audit must replay from its original evidence')


def verify(outcome, capability, floor, cap, seed):
    spent = outcome['spent']
    if outcome['refused'] or not 0 < spent <= TOTAL or outcome['paid_losses'] != 0:
        raise ValueError('the qualifying learner must follow its protected outcome and interaction envelope')
    timeline, attempts, monitored, launches = (outcome[k] for k in ('timeline', 'attempts', 'monitored', 'service'))
    if (len(attempts) > ATTEMPTS or tuples(timeline[0]) != (0, None)
            or [time for time, _ in timeline] != sorted({time for time, _ in timeline})):
        raise ValueError('the policy can issue only finitely many metered certificates in chronological order')
    previous = 0
    for index, attempt in enumerate(attempts):
        audit = attempt['audit']
        if (not previous <= attempt['start'] <= audit['start'] <= audit['finish'] == attempt['finish'] <= spent
                or 'seed' in audit and audit['seed'] != f'{seed}:{index}'
                or attempt['approved'] != (audit['status'] == 'approved') or attempt['approved'] and not attempt['rules']):
            raise ValueError('an active policy needs a completed independent stage with a matched result')
        previous = attempt['finish']
        verify_audit(audit, capability, floor, cap)
    start_times = [item[0] for item in launches]
    if start_times != sorted(set(start_times)):
        raise ValueError('each service budget must activate once in order')
    for index, (clock, attempt, cap_requests) in enumerate(launches):
        audit = attempts[attempt]
        cutoff = start_times[index+1] if index+1 < len(start_times) else spent
        if (not audit['approved'] or not audit['finish'] <= clock <= cutoff
                or cap_requests != audit['audit']['service_requests']
                or tuples(live_at(timeline, clock)) != tuples(audit['rules'])
                or sum(clock <= item[0] < cutoff for item in monitored) > cap_requests
                or any(command not in capability.allowed_commands
                       for _, sequence in audit['rules'] for command in sequence)):
            raise ValueError('a live request must use an authenticated approved policy within its lease')
    roles = Random(f'recurrent-online-role:{seed}')
    raw, live = [], []
    previous = 0
    for start, finish, end, offered, value, reference in monitored:
        if (not previous <= start < finish <= end <= spent or not 1 <= end-start <= 2*cap
                or offered != (roles.random() < OPERATIONAL) or not 0 <= value <= 1.
                or reference is not None and not floor <= reference <= 1.
                or live_at(timeline, start) is None or not any(clock <= start for clock in start_times)):
            raise ValueError('the complete service request and randomized assignment must reproduce')
        previous = end
        if value < floor:
            raw.append(finish)
            if offered:
                live.append(finish)
    if raw != list(outcome['raw_losses']) or live != list(outcome['operational_losses']) or len(raw) > ATTEMPTS:
        raise ValueError('raw and operational harm must agree with the common protected service records')
