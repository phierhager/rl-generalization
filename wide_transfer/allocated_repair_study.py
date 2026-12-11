"""Validate complete recovery, feedback, assignment and monitoring receipts."""

from wide_transfer.allocated_feedback_study import verify_screen
from wide_transfer.allocated_repair import ARMS
from wide_transfer.allocated_repair_qualification import verify_audit
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.feedback_composition import followup_program
from wide_transfer.feedback_role_study import check_role, compact_evidence
from wide_transfer.gain_allocation import ARMS as ALLOCATIONS
from wide_transfer.guarded_study import validate_proof, validate_record
from wide_transfer.guarded_transfer import SCOPE_EPISODES
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.protected_prefix_study import FITTING, replay_monitor
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as MONITOR_ARMS, check_audit, check_scope


COMMON_FIT = (*FITTING[:FITTING.index('feedback')], 'context')


def check_repair(panel, row, identity, seed, spec, arm):
    record = row['arms'][arm]
    repair, timeline = record['repair'], record['timeline']
    cap = spec.horizon + 1
    check_budget(record, ADMISSION_ARMS[1], cap)
    validate_record(dict(record, repair=None, scope_exits=()), row['baseline'], row['ceiling'], spec.horizon,
                    row['switch'], row['clocks'], identity)
    for start, end, remaining, changed, loss in record['scope_exits']:
        lease = live_at(timeline, start)
        if lease is None:
            raise ValueError('a guard withdrawal requires a live controller')
        program = lease[0]
        maximum = len(program[0]) + (len(program[1][-1]) if followup_program(program) else 0)
        if (not record['initial_time'] <= start < end <= record['spent'] or not 1 <= remaining <= spec.horizon
                or not 0 <= changed <= maximum or loss != (end in record['raw_losses'])):
            raise ValueError('a guard withdrawal departed from its certified command envelope')
    check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
    if panel.monitor == 'common_rate':
        replay_monitor(record)
    else:
        check_scope(record, MONITOR_ARMS[1])
    if repair is None:
        return
    proof = repair['proof']
    active = live_at(timeline, repair['finish'])
    if (not record['initial_time'] < repair['start'] <= repair['finish'] <= record['spent']
            or live_at(timeline, repair['start']) is not None or (active is not None) != repair['approved']
            or repair['approved'] != bool(proof and proof['approved'])):
        raise ValueError('the repair lease and its independent approval disagree')
    scope = repair['scope_fit']
    challenge_count = len(scope['challenge']) if scope is not None else 0
    matched = record
    if proof is not None:
        total = proof['audit_episodes'] + SCOPE_EPISODES
        validate_proof(proof, total)
        matched = dict(record, budget=dict(record['budget'], audit_episodes=total + challenge_count))
    balanced = arm == ARMS[0]
    verify_audit(record, cap, f'repair:{seed}', spec.baseline, ALLOCATIONS[0] if balanced else ALLOCATIONS[2],
                 reject_unsafe=not balanced)
    check_context(repair, CONTEXT_ARMS[1], spec)
    check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
    parent = dict(record, repair=dict(repair, candidate=repair['parent']),
                  budget=dict(record['budget'], fit_finished=repair['feedback_start']))
    check_event_log(panel, parent, identity, seed, spec, None)
    verify_screen(panel, record, identity, seed, arm, active)
    check_role(panel, matched, identity, seed, panel.scope_arm, active)


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the registered identity or recovery clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('the unprotected interface must refuse')
        return
    control = arms[ARMS[0]]
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, regime) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the reference and feasible oracle bracket must preserve their payoff bounds')
    for arm, record in arms.items():
        initial = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
        if (any(record[key] != control[key] for key in initial) or record['alarms'][:1] != control['alarms'][:1]
                or bool(record['repair']) != bool(control['repair'])):
            raise ValueError('the experiment must share all evidence through the first repair trigger')
        if record['repair'] is not None:
            fields = COMMON_FIT if arm == ARMS[2] else FITTING
            if any(record['repair'][key] != control['repair'][key] for key in fields):
                raise ValueError('the audit methods changed a shared stage of fitting')
        check_repair(panel, row, identity, seed, spec, arm)


def compact(row):
    compact_evidence(row)
    for outcome in row['arms'].values():
        repair = outcome.get('repair')
        if repair is not None and repair['audit_log'] is not None:
            repair['audit_log'] = dict(start=repair['audit_log']['start'])
