"""Verify the fixed and sequential audit arms against their original receipts."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.feedback_composition import ARMS as COMPOSITION_ARMS, followup_program
from wide_transfer.feedback_composition_study import check_screen
from wide_transfer.feedback_role_study import check_role, compact_evidence
from wide_transfer.guarded_study import validate_proof, validate_record
from wide_transfer.guarded_transfer import SCOPE_EPISODES
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_drift import verify as verify_drift
from wide_transfer.protected_prefix_evaluation import SCOPE_ARM, verdict
from wide_transfer.protected_prefix_repair import verify_audit
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as MONITOR_ARMS, LAWS, check_audit, check_scope
from wide_transfer.scope_shift_monitor import ScopeAudit, ScopeShift
from wide_transfer.triggered_audit_transfer import PHASES
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


DRAWS = tuple(range(1156800, 1158848))
ENGINEERING = 1159199
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 48, 8
FITTING = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled', 'event_start',
           'event_evidence', 'parent', 'feedback_start', 'feedback', 'candidate', 'context', 'scope_fit')


def replay_monitor(outcome):
    repair, alarms = outcome['repair'], outcome['alarms']
    episodes = outcome['monitored_episodes']
    indices = outcome['withdrawal_trials']
    if (list(indices) != sorted(set(indices)) or len(indices) != len(outcome['scope_exits'])
            or any(not 1 <= index <= episodes for index in indices)
            or len(alarms) > 2 or list(alarm['trial'] for alarm in alarms) != sorted({alarm['trial'] for alarm in alarms})):
        raise ValueError('the withdrawal stream must preserve the retirement and guarded outcome order')
    indices = set(indices)
    bounds = outcome['initial_scope'], repair and repair['scope_audit']
    if len(alarms) > sum(bound is not None for bound in bounds):
        raise ValueError('a withdrawal requires a live audited controller')
    start = 0
    for index, (bound, kind) in enumerate(zip(bounds, (ScopeShift, WithdrawalChangeEvidence), strict=True)):
        if bound is None:
            continue
        alarm = alarms[index] if index < len(alarms) else None
        finish = alarm['trial'] if alarm is not None else episodes
        if not start <= finish <= episodes or alarm is not None and start == finish:
            raise ValueError('the monitoring timeline must end on a complete candidate trial')
        watch = kind(ScopeAudit(**bound))
        for clock in range(start + 1, finish + 1):
            if alarm is not None and clock == finish and alarm['cause'] == 'raw_loss':
                break
            expected = alarm is not None and clock == finish and alarm['cause'] == 'scope'
            if watch.add(clock in indices) != expected:
                raise ValueError('a scope alarm did not follow the precommitted monitor')
        start = finish
    if start != episodes:
        raise ValueError('monitoring requires an independent guard audit')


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
            raise ValueError('a scope withdrawal departed from its certified command envelope')
    check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
    if arm == ARMS[2]:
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
    match = record
    if proof is not None:
        total = proof['audit_episodes'] + SCOPE_EPISODES + challenge_count
        if arm == ARMS[0] and total != record['budget']['audit_episodes']:
            raise ValueError('the fixed audit must complete its registered reserve')
        validate_proof(proof, total - challenge_count)
        match = dict(record, budget=dict(record['budget'], audit_episodes=total))
    if arm == ARMS[0]:
        check_audit(repair['scope_audit'], proof, f'repair:{seed}')
    else:
        verify_audit(record, cap, seed, spec.baseline)
    check_context(repair, CONTEXT_ARMS[1], spec)
    check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
    parent = dict(record, repair=dict(repair, candidate=repair['parent']),
                  budget=dict(record['budget'], fit_finished=repair['feedback_start']))
    check_event_log(panel, parent, identity, seed, spec, None)
    check_screen(panel, record, identity, seed, COMPOSITION_ARMS[1], active)
    check_role(panel, match, identity, seed, panel.scope_arm, active)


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
    fixed = arms[ARMS[0]]
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, regime) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the reference and feasible oracle bracket must preserve their payoff bounds')
    for arm, record in arms.items():
        start_fields = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
        if (any(record[key] != fixed[key] for key in start_fields) or record['alarms'][:1] != fixed['alarms'][:1]
                or bool(record['repair']) != bool(fixed['repair'])):
            raise ValueError('the experiment must share all evidence through the first withdrawal')
        if record['repair'] is not None and (any(record['repair'][key] != fixed['repair'][key] for key in FITTING)
                                              or record['budget']['fit_finished'] != fixed['budget']['fit_finished']):
            raise ValueError('the audit methods changed the same frozen fitted guard')
        check_repair(panel, row, identity, seed, spec, arm)
    early, monitored = (arms[arm]['repair'] for arm in ARMS[1:])
    if early != monitored:
        raise ValueError('the two monitoring arms must share the exact stopped certificate')
    eligible = regime == 'dynamics' and early is not None and early['approved'] and early['start'] >= switch
    verify_drift(row['drift'], early['scope_audit'] if eligible else None, eligible, seed, spec.horizon + 1)


def matrix(design):
    design.lock()
    panel = design.PANEL
    eligible = [name for name, spec in panel.families.items() if spec.qualified]
    partitions = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS
                  for name, spec in panel.families.items()}
    if (len(eligible) != 3 or panel.controls != 2 or panel.scope_arm != SCOPE_ARM
            or tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING
            or design.SHARDS != partitions or any(tuple(panel.regimes(name)) != LAWS for name in eligible)):
        raise ValueError('the panel must retain the sealed draws, laws, and shard counts')
    jobs = [dict(family=family, shard=index) for family, count in partitions.items() for index in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def roster(design, family, shard, engineering=False):
    partitions = design.SHARDS[family]
    if not 0 <= shard < partitions:
        raise ValueError('the shard is outside the declared partition')
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::partitions]
    return product((family,), design.regimes(family), draws)


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as save:
        for identity in roster(design, family, shard, engineering):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
            count += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=count))


def compact(row):
    compact_evidence(row)
    if row.get('drift') is not None:
        for trace in row['drift'].values():
            del trace['observations']
    for outcome in row['arms'].values():
        repair = outcome.get('repair')
        if repair is not None:
            repair.pop('audit_log', None)


def family_report(design, family, source, output):
    paths = sorted(source.rglob('*.jsonl.gz'))
    planned = {f'{family}-{index}.jsonl.gz': index for index in range(design.SHARDS[family])}
    if len(paths) != len(planned) or {path.name for path in paths} != set(planned):
        raise ValueError('the report needs every original shard from this family')
    seal = design.lock()
    by_law = {law: [] for law in design.regimes(family)}
    receipts = []
    for path in paths:
        shard = planned[path.name]
        pending = set(roster(design, family, shard))
        receipt, rows = verified_shard(path, seal)
        receipts.append(dict(family=family, shard=shard, **receipt))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            pending.remove(identity)
            validate(design.PANEL, row, identity)
            compact(row)
            by_law[identity[1]].append(row)
        if pending:
            raise ValueError('the original shard omitted registered identities')
    cells = [cell for law, rows in by_law.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(design, source, output):
    jobs = matrix(design)['include']
    paths = sorted(source.rglob('*.json'))
    by_name = {path.stem: path for path in paths}
    if len(paths) != len(by_name) or set(by_name) != set(design.FAMILIES):
        raise ValueError('the assessment requires a report from every registered family')
    cells, receipts = [], []
    for family in design.FAMILIES:
        archive = read_json(by_name[family])
        planned = {(item['family'], item['shard']) for item in jobs if item['family'] == family}
        found = {(item['family'], item['shard']) for item in archive['receipts']}
        if (found != planned or len(found) != len(archive['receipts'])
                or any(cell['family'] != family for cell in archive['cells'])):
            raise ValueError('the independently verified family reports changed a cohort')
        cells.extend(archive['cells'])
        receipts.extend(archive['receipts'])
    if sum(row['rows'] for row in receipts) != len(DRAWS) * sum(len(design.regimes(family)) for family in design.FAMILIES):
        raise ValueError('the registered assessment omitted cases')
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
    generator.add_argument('--shard', type=int, required=True)
    generator.add_argument('--engineering', action='store_true')
    generator.add_argument('--output', type=Path, required=True)
    family = operations.add_parser('family-report')
    family.add_argument('--family', required=True)
    family.add_argument('--source', type=Path, required=True)
    family.add_argument('--output', type=Path, required=True)
    final = operations.add_parser('assemble')
    final.add_argument('--source', type=Path, required=True)
    final.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering)
    elif args.operation == 'family-report':
        family_report(design, args.family, args.source, args.output)
    else:
        assemble(design, args.source, args.output)
