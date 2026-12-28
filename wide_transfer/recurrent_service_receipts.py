"""Replay metering, operational roles, pressure modes, and service alarms."""

from bisect import bisect_right
from random import Random

from online_split_audit import lower_mean
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS
from wide_transfer.recurrent_option_receipts import verify_audit
from wide_transfer.recurrent_service_online import ARMS, LeaseMonitor, service_allocation, service_mode


def verify(receipt, capability, floor, cap, seed, arm):
    spent = receipt['spent']
    if receipt['refused'] or not 0 < spent <= TOTAL or receipt['paid_losses'] != 0:
        raise ValueError('a qualified execution requires its independent interaction and payout envelope')
    timeline, attempts, monitored = (receipt[key] for key in ('timeline', 'attempts', 'monitored'))
    if (len(attempts) > ATTEMPTS or tuples(timeline[0]) != (0, None)
            or [time for time, _ in timeline] != sorted({time for time, _ in timeline})):
        raise ValueError('lease attempts and releases must be chronologically metered')
    previous = 0
    for index, attempt in enumerate(attempts):
        audit = attempt['audit']
        if (not previous <= attempt['start'] <= audit['start'] <= audit['finish'] == attempt['finish'] <= spent
                or 'seed' in audit and audit['seed'] != f'{seed}:{index}'
                or attempt['approved'] != (audit['status'] == 'approved') or attempt['approved'] and not attempt['rules']):
            raise ValueError('each offer requires its independently completed fixed policy audit')
        previous = attempt['finish']
        verify_audit(audit, capability, floor, cap)

    launches = receipt['service']
    times = [time for time, _, _ in launches]
    if times != sorted(set(times)):
        raise ValueError('each metered service period must launch once')
    for index, (time, attempt, requests) in enumerate(launches):
        detail = attempts[attempt]
        end = times[index+1] if index+1 < len(times) else spent
        if (not detail['approved'] or not detail['finish'] <= time <= end
                or requests != detail['audit']['service_requests'] or tuples(live_at(timeline, time)) != tuples(detail['rules'])
                or sum(time <= step[0] < end for step in monitored) > requests
                or any(command not in capability.allowed_commands for _, rules in detail['rules'] for command in rules)):
            raise ValueError('ordinary and protected service requests must count against their certified lease')

    catalogue = capability.catalogue
    operation, _ = service_allocation(catalogue, arm)
    if receipt['operation'] != operation or receipt['ordinary_mode'] != catalogue.ordinary:
        raise ValueError('the operational share must follow the verified reset catalogue')
    roles = Random(f'recurrent-online-role:{seed}')
    probes = Random(f'recurrent-service-pressure:{seed}')
    alarms = {tuple(item) for item in receipt['alarms']}
    raw, live, previous, index = [], [], 0, -1
    invalid = False
    for (start, finish, end, offered, value, reference), recorded in zip(monitored, receipt['service_modes'], strict=True):
        time, mode, authenticated = recorded
        if (invalid or not previous <= start < finish <= end <= spent or end-start > 2*cap
                or offered != (roles.random() < operation) or time != start or type(authenticated) is not bool
                or mode != service_mode(catalogue, arm, offered, probes)
                or not 0 <= value <= 1. or reference is not None and not floor <= reference <= 1.
                or live_at(timeline, start) is None):
            raise ValueError('each service outcome needs its complete, randomized, verified scope and role')
        previous = end
        lease = bisect_right(times, start)-1
        if lease < 0:
            raise ValueError('service requires a preceding certified lease')
        if index != lease:
            index = lease
            ordinary = attempts[launches[index][1]]['audit']['ordinary']
            anchor = lower_mean([item[0] for item in ordinary], MONITOR_TAIL)
            monitor = LeaseMonitor(anchor, floor, arm != ARMS[0])
        if value < floor:
            raw.append(finish)
            if offered:
                live.append(finish)
        if not authenticated:
            cause, invalid = 'mode_mismatch', True
        elif value < floor:
            cause = 'raw_loss'
        elif mode == catalogue.ordinary:
            cause = monitor.alarm(value, reference)
        else:
            cause = None
        if cause is not None and (end, cause) not in alarms:
            raise ValueError('an invalidating service outcome must immediately withdraw its policy')
    if raw != list(receipt['raw_losses']) or live != list(receipt['operational_losses']) or len(raw) > ATTEMPTS:
        raise ValueError('direct operational harm must match the actual mode and role ledger')
