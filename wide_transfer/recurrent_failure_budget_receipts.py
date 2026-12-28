"""Independently replay metered admission, individual reset receipts, and risk spending."""

from bisect import bisect_right
from math import log
from random import Random

from online_split_audit import log_evidence, lower_mean
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.recurrent_option_online import ATTEMPTS, FIT_CHARGE, GAIN_RESERVE, TAIL
from wide_transfer.recurrent_pressure_admission_development import RESET_REPEATS
from wide_transfer.recurrent_service_online import LeaseMonitor


def verify_admission(audit, capability, floor, cap, seed):
    start, finish, status = (audit[key] for key in ('start', 'finish', 'status'))
    evidence = audit.get('entry_evidence')
    if evidence is None:
        if start != finish or status not in ('lease_budget', 'proposal_missing', 'mode_mismatch'):
            raise ValueError('an empty audit needs a recorded pre-admission rejection')
        return
    jobs = list(pressures(capability)[:-1]) * RESET_REPEATS
    Random(f'recurrent-short-admission:{seed}').shuffle(jobs)
    ordinary = capability.catalogue.ordinary
    jobs.extend([ordinary] * GAIN_RESERVE)
    if not 0 < len(evidence) <= len(jobs) or finish-start != sum(row[2] for row in evidence):
        raise ValueError('every protected audit reset must charge its actual duration')
    causes = []
    for (mode, raw, interactions, valid), expected in zip(evidence, jobs):
        if mode != expected or not 0. <= raw <= 1. or type(valid) is not bool or not 1 <= interactions <= cap:
            raise ValueError('audit modes and validated returns must follow the fixed independent schedule')
        cause = None
        if not valid:
            cause = 'mode_mismatch'
        elif raw < floor:
            cause = 'ordinary_loss' if mode == ordinary else 'probe_loss'
        causes.append(cause)
    if any(causes[:-1]) or causes[-1] and causes[-1] != status:
        raise ValueError('a failed entry measurement must halt its audit immediately')
    if causes[-1] is not None:
        return
    if len(evidence) != len(jobs):
        raise ValueError('positive entry requires the complete fixed audit')
    ordinary_values = [row[1] for row in evidence if row[0] == ordinary]
    positive = (any(value > 0. for value in ordinary_values) if floor == 0.
                else log_evidence(ordinary_values, floor) > -log(TAIL))
    lower = lower_mean(ordinary_values, TAIL)-floor if positive else 0.
    if audit.get('certified_gain') != lower or status != ('approved' if lower > 0. else 'gain_unresolved'):
        raise ValueError('the independent ordinary sample must reproduce the positive gain decision')


def verify(receipt, capability, floor, cap, seed, risks, after_loss):
    if receipt['refused']:
        if receipt != dict(refused=True, spent=0):
            raise ValueError('refusal must spend no interactions and release nothing')
        return
    requests, attempts = receipt['reset_receipts'], receipt['attempts']
    held, launches = receipt['timeline'], receipt['service']
    if (receipt['paid_losses'] or type(receipt['spent']) is not int or not 0 < receipt['spent'] <= TOTAL
            or len(attempts) > ATTEMPTS):
        raise ValueError('protected service and admission must respect the complete budget')
    previous = 0
    for index, attempt in enumerate(attempts):
        audit = attempt['audit']
        fitting = attempt['fitted']
        if (not previous <= attempt['start'] <= audit['start'] <= audit['finish'] == attempt['finish'] <= receipt['spent']
                or attempt['approved'] != (audit['status'] == 'approved')
                or attempt['kind'] != ('repair' if index else 'initial') or fitting['start'] != attempt['start']
                or audit['start']-attempt['start'] != sum(fitting[key] for key in ('global_charge', 'fit_charge', 'scope_charge'))
                or audit['start'] > min(attempt['start']+FIT_CHARGE, TOTAL-100*cap)):
            raise ValueError('an approved attempt requires its already completed entry audit')
        previous = attempt['finish']
        verify_admission(audit, capability, floor, cap, f'{seed}:{index}')

    times = [time for time, _, _ in launches]
    if times != sorted(set(times)) or len(launches) != sum(attempt['approved'] for attempt in attempts):
        raise ValueError('each positively audited policy must launch exactly once')
    for time, attempt, _ in launches:
        entry = attempts[attempt]
        rules = entry['rules']
        if (not entry['approved'] or entry['finish'] != time or not rules or tuples(live_at(held, time)) != tuples(rules)
                or any(command not in capability.allowed_commands for _, sequence in rules for command in sequence)):
            raise ValueError('a launch must use the audited policy at its recorded release clock')
    catalogue = capability.catalogue
    plan = pressure(catalogue)
    role = Random(f'recurrent-online-role:{seed}')
    order = Random(f'recurrent-online-order:{seed}')
    draw_mode = Random(f'recurrent-service-pressure:{seed}')
    raw, operating, alarms = [], [], []
    seen = set()
    declared_alarms = list(map(tuple, receipt['alarms']))
    outcomes = {row[0]: row for row in receipt['monitored']}
    if len(outcomes) != len(receipt['monitored']):
        raise ValueError('a service request can contain at most one candidate outcome')
    previous = 0
    lease = -1
    permanently_withdrawn = False
    for start, end, offered, mode, checks in requests:
        index = bisect_right(times, start)-1
        if index < 0 or permanently_withdrawn or not previous <= start < end <= receipt['spent'] or end-start > 2*cap:
            raise ValueError('each service request requires a live lease and one metered protected pair')
        launch, attempt, _ = launches[index]
        entry = attempts[attempt]
        rules = entry['rules']
        if not rules or attempts[attempt]['finish'] != launch or tuples(live_at(held, start)) != tuples(rules):
            raise ValueError('the service request must use its audited policy')
        if index != lease:
            ordinary = [value for selected, value, _, _ in entry['audit']['entry_evidence'] if selected == catalogue.ordinary]
            monitor = LeaseMonitor(lower_mean(ordinary, MONITOR_TAIL), floor, True)
            lease = index
        interval = len(raw) if after_loss else attempt
        if interval >= len(risks):
            raise ValueError('a new risk allocation is required before further operation')
        p = min(OPERATIONAL, plan.operation_cap(risks[interval]))
        expected_offer = role.random() < p
        expected_mode = catalogue.ordinary if expected_offer else draw_mode.choices(catalogue.names, weights=plan.modes)[0]
        before = order.getrandbits(1)
        if (live_at(receipt['release_probability'], start) != p or offered != expected_offer or mode != expected_mode
                or type(offered) is not bool
                or not 1 <= len(checks) <= 2
                or any(candidate != expected or type(candidate) is not bool or type(valid) is not bool
                       for (candidate, valid), expected in zip(checks, (not before, bool(before))))):
            raise ValueError('the exposure and individual pre-action receipts must follow the drawn scope and order')
        previous = end
        value, baseline = floor, None
        if any(candidate for candidate, _ in checks):
            _, finish, billed, offered_outcome, value, baseline = outcomes[start]
            seen.add(start)
            if (not start < finish <= end or billed != end or offered_outcome != offered or not 0. <= value <= 1.
                    or baseline is not None and not floor <= baseline <= 1.):
                raise ValueError('each candidate payout must use the metered and separately authenticated reset')
            if any(candidate and not valid for candidate, valid in checks) and value != floor:
                raise ValueError('an unauthenticated candidate reset must take the known retreat')
            if value < floor:
                raw.append(finish)
                if offered:
                    operating.append(finish)
        invalid = any(not valid for _, valid in checks)
        must_end_on_first = not checks[0][1] or checks[0][0] and value < floor
        if must_end_on_first and len(checks) != 1:
            raise ValueError('the pair cannot continue after its first invalid reset or raw failure')
        if len(checks) == 1 and not invalid and value >= floor:
            raise ValueError('an ordinary complete request needs both independent reset receipts')
        cause = None
        if invalid:
            cause = 'mode_mismatch'
        elif value < floor:
            cause = 'raw_loss'
        elif mode == catalogue.ordinary:
            cause = monitor.alarm(value, baseline)
        if cause is not None:
            alarms.append((end, cause))
            if live_at(held, end) is not None:
                raise ValueError('invalid evidence must halt the deployment immediately')
        permanently_withdrawn = invalid or offered and value < floor
    if [item for item in declared_alarms if item[1] != 'contract'] != alarms:
        raise ValueError('raw, receipt, and gain alarms must reproduce from the chronological evidence')
    if any(cause == 'contract' and (live_at(held, time) is not None or any(start >= time for start, *_ in requests))
           for time, cause in declared_alarms):
        raise ValueError('a lost pressure scope must end all further operation')
    if set(outcomes) != seen or raw != list(receipt['raw_losses']) or operating != list(receipt['operational_losses']):
        raise ValueError('each loss must be attributed to the actual role and verified paired request')
    live_rules, shares = [(0, None)], [(0, 0.)]
    events = [(time, True, index) for time, index, expiry in launches if expiry == TOTAL]
    events.extend((time, False, cause) for time, cause in declared_alarms)
    active = False
    for time, release, payload in sorted(events, key=lambda event: (event[0], not event[1])):
        if not 0 < time <= receipt['spent'] or active == release:
            raise ValueError('only an independently audited launch or chronological withdrawal may change availability')
        if release:
            interval = bisect_right(raw, time) if after_loss else payload
            if interval >= len(risks) or any(loss <= time for loss in operating):
                raise ValueError('a release requires unused protected risk and no operational failure')
            live_rules.append((time, attempts[payload]['rules']))
            shares.append((time, min(OPERATIONAL, plan.operation_cap(risks[interval]))))
        else:
            live_rules.append((time, None))
            shares.append((time, 0.))
        active = release
    if tuples(held) != tuples(live_rules) or tuples(receipt['release_probability']) != tuples(shares):
        raise ValueError('every checkpoint must see the policy and risk share derived from launches and withdrawals')
