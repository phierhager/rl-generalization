"""Verify scoped feedback generalization from signed paired policy records."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.decision_guard import DecisionGuard
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.feedback_composition import ARMS as COMPOSITION_ARMS, compile_program, followup_program, restore_trial
from wide_transfer.feedback_composition_study import check_screen, check_trace, normalized_program
from wide_transfer.feedback_role_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, verdict
from wide_transfer.feedback_role_guard import ARMS, MINIMUM_ADDITIONAL, ROLE_TRIALS, guarded_policy
from wide_transfer.feedback_role_scope import fit, lease
from wide_transfer.guarded_study import validate_record
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, LAWS, check_audit, check_scope
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.triggered_audit_transfer import PHASES


def scope_trace(record, horizon):
    observation, steps, raw = record
    if (len(observation) != 2 or type(observation[1]) is not int
            or any(len(outcome[0]) != 2 or (outcome[0][1] is None) != outcome[3]
                   or not outcome[3] and type(outcome[0][1]) is not int
                   for _, _, outcome in steps)):
        raise ValueError('the scope log must preserve its public pre-action readings')
    check_trace((observation[0], [(remaining, action, (outcome[0][0], *outcome[1:]))
                                  for remaining, action, outcome in steps], raw), horizon)
    return restore_trial(record), raw


def normalized_lease(ticket):
    program, (time, roles, veto, shared) = ticket
    return normalized_program(program), (
        tuple(map(tuple, time)), tuple((cue, action, reading, tuple(prior)) for cue, action, reading, prior in roles),
        tuple(map(tuple, veto)), shared,
    )


def check_role(panel, record, identity, seed, arm, active):
    repair = record['repair']
    program, receipt = repair['candidate'], repair['scope_fit']
    if (receipt is not None) != followup_program(program):
        raise ValueError('every follow-up proposal must fit its own public scope')
    if receipt is None:
        return
    family, regime, _ = identity
    horizon, floor = panel.families[family].horizon, panel.families[family].baseline
    native = panel.construct(family, regime, 0, f'role-replay:{seed}')
    try:
        reference = DeadlineController(panel.reference(native))
    finally:
        native.close()
    proposed = compile_program(reference, program, horizon)
    unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
    samples = [scope_trace(item, horizon) for item in receipt['scope']]
    if len(samples) != SCOPE_EPISODES or any(not follows(unscoped, trial) for trial, _ in samples):
        raise ValueError('scope evidence must follow the exact unguarded feedback candidate')
    known = fit(samples, reference, proposed, floor, SCOPE_REPEATS)
    tickets = tuple(lease(program, known, share) for share in (False, True))
    strict, broader = (guarded_policy(reference, ticket, horizon) for ticket in tickets)
    challenge = [scope_trace(item, horizon) for item in receipt['challenge']]
    extra = sum(changed_decision(trial, strict) for trial, _ in challenge)
    supported = extra >= MINIMUM_ADDITIONAL and all(value >= floor for _, value in challenge)
    shared = bool(arm == ARMS[1] and supported)
    proof, budget = repair['proof'], record['budget']
    if (len(challenge) != (ROLE_TRIALS if known.roles else 0)
            or any(not follows(broader, trial) for trial, _ in challenge)
            or receipt['extra_changes'] != extra or receipt['supported'] is not supported or receipt['shared'] is not shared
            or receipt['permitted_roles'] != len(known.roles)
            or normalized_lease(receipt['selected']) != normalized_lease(tickets[shared])
            or proof['scope_episodes'] != len(samples) or proof['scope_losses'] != sum(value < floor for _, value in samples)
            or proof['audit_episodes'] != budget['audit_episodes'] - len(samples) - len(challenge)
            or proof['scope'] != len({entry[:2] for entry in known.time})
            or not budget['audit_episodes'] <= repair['finish'] - budget['fit_finished']
            <= budget['audit_episodes'] * (horizon + 1)
            or (active is not None) != repair['approved']
            or active is not None and normalized_lease(active) != normalized_lease(tickets[shared])):
        raise ValueError('the released scope, challenge and metered independent audit did not replay')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the matched cohort or recovery clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('an unprotected task issued a feedback action')
        return
    left, right = (arms[arm] for arm in ARMS)
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    if any(left[key] != right[key] for key in shared) or left['alarms'][:1] != right['alarms'][:1]:
        raise ValueError('the initial policy and first alarm must be paired')
    original, composed = left['repair'], right['repair']
    if (original is None) != (composed is None):
        raise ValueError('feedback choice changed admission')
    if original is not None:
        common = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled', 'event_start',
                  'event_evidence', 'parent', 'feedback_start', 'feedback', 'candidate', 'context')
        if any(original[key] != composed[key] for key in common):
            raise ValueError('both arms must share all evidence through the follow-up screen')
    left_scope = original and original['scope_fit']
    right_scope = composed and composed['scope_fit']
    shared_scope = ('scope', 'challenge', 'extra_changes', 'supported', 'permitted_roles')
    if (bool(left_scope) != bool(right_scope)
            or left_scope and any(left_scope[key] != right_scope[key] for key in shared_scope)):
        raise ValueError('both arms must share evidence through the scope challenge')
    if (not right_scope or not right_scope['shared']) and left != right:
        raise ValueError('the choice of arm changed equal executable scopes')
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, regime) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the registered oracle bracket or reference changed')
    for arm, record in arms.items():
        check_budget(record, ADMISSION_ARMS[1], spec.horizon + 1)
        # The predecessor checker assumes at most three changes. Check the larger executable bound here.
        for start, end, remaining, changed, fell_below in record['scope_exits']:
            lease = live_at(record['timeline'], start)
            if lease is None:
                raise ValueError('a scope withdrawal must have an active controller')
            program = lease[0]
            maximum = len(program[0]) + (len(program[1][-1]) if followup_program(program) else 0)
            if (not record['initial_time'] <= start < end <= record['spent'] or not 1 <= remaining <= spec.horizon
                    or not 0 <= changed <= maximum or fell_below != (end in record['raw_losses'])):
                raise ValueError('a scope withdrawal left the verified feedback envelope')
        repair = record['repair']
        scope_fit = repair and repair['scope_fit']
        ledger = dict(record, scope_exits=())
        if scope_fit:
            # The inherited ledger checks the total reserve. check_role verifies its three parts below.
            proof = repair['proof']
            ledger['repair'] = dict(repair, proof=dict(proof, audit_episodes=proof['audit_episodes']
                                                        + len(scope_fit['challenge'])))
        validate_record(ledger, baseline, ceiling, spec.horizon, switch, clocks, identity)
        for phase in PHASES:
            score = record['scores'][phase]['guarded']
            if (not 0. <= score['double_followup'] <= 1. or not score['double_followup'] <= score['followup'] <= 2.
                    or not 0. <= score['widened_scope'] <= 1.
                    or (arm == ARMS[0] and score['widened_scope'] != 0.)):
                raise ValueError('the fresh assessment left the executable feedback cap')
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        if repair is not None:
            check_context(repair, CONTEXT_ARMS[1], spec)
            check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
            parent = dict(record, repair=dict(repair, candidate=repair['parent']),
                          budget=dict(record['budget'], fit_finished=repair['feedback_start']))
            check_event_log(panel, parent, identity, seed, spec, None)
            active = live_at(record['timeline'], repair['finish'])
            check_screen(panel, record, identity, seed, COMPOSITION_ARMS[1], active)
            check_role(panel, record, identity, seed, arm, active)
            check_audit(repair['scope_audit'], repair['proof'], f'repair:{seed}')


def matrix(design):
    design.lock()
    panel = design.PANEL
    eligible = [family for family, spec in panel.families.items() if spec.qualified]
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS
                  for family, spec in panel.families.items()}
    if (len(eligible) != 3 or panel.controls != 2 or tuple(design.DRAWS) != DRAWS
            or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or any(tuple(panel.regimes(family)) != LAWS for family in eligible)):
        raise ValueError('the qualification needs the sealed draws, laws and shard counts')
    jobs = [dict(family=family, shard=index) for family, count in partitions.items() for index in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def roster(design, family, shard, engineering=False):
    partitions = design.SHARDS[family]
    if not 0 <= shard < partitions:
        raise ValueError('the shard is outside the registered partition')
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::partitions]
    return product((family,), design.regimes(family), draws)


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    records = 0
    with compressed_records(path) as save:
        for identity in roster(design, family, shard, engineering):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
            records += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=records))


def compact_evidence(row):
    """Drop replay-only trace arrays after verifying the full signed record."""
    for outcome in row['arms'].values():
        repair = outcome.get('repair')
        if repair is None:
            continue
        if repair['feedback'] is not None:
            repair['feedback'] = dict(corrections=repair['feedback']['corrections'])
        event = repair['event_evidence']
        if event is not None and 'log' in event:
            event['log'] = range(len(event['log']))
            event.pop('paths', None)
        scope = repair['scope_fit']
        if scope is not None:
            repair['scope_fit'] = dict(challenge=bool(scope['challenge']), supported=scope['supported'],
                                       shared=scope['shared'])


def family_report(registration, family, shards):
    design = import_module(registration)
    seal = design.lock()
    groups = {law: [] for law in design.regimes(family)}
    receipts = []
    for path, shard in shards:
        receipt, rows = verified_shard(path, seal)
        receipts.append(dict(family=family, shard=shard, **receipt))
        identities = set(roster(design, family, shard))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            if identity not in identities:
                raise ValueError('the report found a duplicate or unregistered draw')
            validate(design.PANEL, row, identity)
            identities.remove(identity)
            compact_evidence(row)
            groups[identity[1]].append(row)
        if identities:
            raise ValueError('a shard omitted registered draws')
    cells = [cell for law, rows in groups.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))]
    return cells, receipts


def report(design, source, output):
    jobs = matrix(design)['include']
    paths = sorted(source.rglob('*.jsonl.gz'))
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the comparison requires exactly its registered shards')
    cells, receipts = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        reports = [pool.submit(family_report, design.__name__, family,
                               [(path, expected[path.name]['shard']) for path in paths
                                if expected[path.name]['family'] == family])
                   for family in design.FAMILIES]
        for job in reports:
            family_cells, family_receipts = job.result()
            cells.extend(family_cells)
            receipts.extend(family_receipts)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    generator = operations.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--shard', required=True, type=int)
    generator.add_argument('--engineering', action='store_true')
    generator.add_argument('--output', required=True, type=Path)
    reporter = operations.add_parser('report')
    reporter.add_argument('--source', required=True, type=Path)
    reporter.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    registration = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(registration)))
    elif args.operation == 'generate':
        generate(registration, args.family, args.shard, args.output, args.engineering)
    else:
        report(registration, args.source, args.output)
