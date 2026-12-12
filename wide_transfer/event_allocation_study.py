"""Generate and independently check the three protected logging arms."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_evaluation import (
    ARMS, CONTROLS, DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, TREATMENT, verdict,
)
from wide_transfer.event_timed_repair import (
    ARMS as EVENT_ARMS, CHALLENGE_EPISODES, DISCOVERY_EPISODES, RESERVE, SCREEN_EPISODES, search_window, select,
)
from wide_transfer.event_timed_study import normalized_event
from wide_transfer.event_trial_allocation import EventLog
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.repair_validation_study import normalized
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope
from wide_transfer.shared_event_log import best, logger_bank
from wide_transfer.shared_event_study import validate as validate_controls
from wide_transfer.triggered_audit_transfer import PHASES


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


def check_log(panel, record, identity, seed, spec, active):
    repair, budget = record['repair'], record['budget']
    prior, start, evidence = (repair[key] for key in ('scheduled', 'event_start', 'event_evidence'))
    cap, finish = spec.horizon + 1, budget['fit_finished']
    span = search_window(prior, spec.horizon)
    eligible = span is not None and start + RESERVE * cap <= budget['fit_deadline']
    if not repair['start'] <= start <= finish or (evidence is not None) != eligible:
        raise ValueError('the allocated log changed the common fitting reserve')
    if evidence is None:
        if start != finish:
            raise ValueError('an absent event log charged interactions')
    else:
        paths, baseline, log, challenged = (evidence[key] for key in ('paths', 'baseline', 'log', 'challenged'))
        if (tuple(evidence['window']) != span or len(paths) != DISCOVERY_EPISODES
                or any(len(path) > spec.horizon or any(type(token) is not int for token in path)
                       for path in (*paths, *(entry[2] for entry in log)))
                or any(not 0. <= val <= 1. for val in (*baseline, *challenged, *(entry[3] for entry in log)))):
            raise ValueError('the allocated log needs complete public paths and bounded raw returns')
        native = panel.construct(identity[0], identity[1], 0, f'allocation-bank:{seed}')
        try:
            reference = DeadlineController(panel.reference(native))
            patterns, policies = logger_bank(reference, prior[0], spec.horizon, paths, span)
        finally:
            native.close()
        if (tuple(map(tuple, evidence['patterns'])) != patterns
                or len(baseline) != (SCREEN_EPISODES if patterns else 0)):
            raise ValueError('allocation changed the wide bank or scheduled trial count')
        estimates = EventLog(policies, paths, spec.horizon, seed).replay(log)
        winner = best(baseline, estimates, spec.baseline)
        episodes = len(paths) + len(baseline) + len(log) + len(challenged)
        if (estimates != {key: tuple(values) for key, values in evidence['estimates'].items()}
                or winner != evidence['winner'] or len(challenged) != (CHALLENGE_EPISODES if winner is not None else 0)
                or not episodes <= finish - start == evidence['interactions'] <= min(episodes, RESERVE) * cap):
            raise ValueError('allocated trial evidence or charges failed replay')
    expected = normalized_event(select(prior, evidence, EVENT_ARMS[1], spec.baseline))
    if normalized_event(repair['candidate']) != expected or active is not None and normalized_event(active[0]) != expected:
        raise ValueError('the exact allocated event policy needs its own fresh audit')


def validate(panel, row, identity):
    arms = row['arms']
    if set(arms) != set(ARMS):
        raise ValueError('every registered comparison needs all three logging arms')
    validate_controls(panel, dict(row, arms={control: arms[control] for control in CONTROLS}), identity)
    family, _, draw = identity
    spec = panel.families[family]
    control, treatment = arms[CONTROLS[1]], arms[TREATMENT]
    if not spec.qualified:
        if treatment != dict(refused=True, spent=0):
            raise ValueError('an unprotected task issued allocated trials')
        return
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    if any(control[key] != treatment[key] for key in shared) or control['alarms'][:1] != treatment['alarms'][:1]:
        raise ValueError('allocation changed the original evidence or first alarm')
    left, right = control['repair'], treatment['repair']
    if (left is None) != (right is None):
        raise ValueError('allocation changed the admission of a repair')
    if left is None or left['event_evidence'] is None:
        if control != treatment:
            raise ValueError('allocation changed an outcome without event trials')
    else:
        shared_repair = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled', 'event_start', 'context')
        if any(left[key] != right[key] for key in shared_repair):
            raise ValueError('allocation changed a stage before the logging decision')
        prior, allocated = left['event_evidence'], right['event_evidence']
        if allocated is None or any(prior[key] != allocated[key] for key in ('paths', 'window', 'baseline', 'patterns')):
            raise ValueError('allocation must keep the same discovery paths, bank and scheduled trials')
        if len(prior['log']) != len(allocated['log']):
            raise ValueError('allocation must keep the same number of ordinary trials')
    seed = f'{panel.namespace}:{family}:{draw}'
    check_budget(treatment, ADMISSION_ARMS[1], spec.horizon + 1)
    validate_record(treatment, row['baseline'], row['ceiling'], spec.horizon, row['switch'], row['clocks'], identity)
    initial = live_at(treatment['timeline'], treatment['initial_time'])
    if initial is not None and normalized_event(initial[0]) != (normalized(treatment['selected']), None):
        raise ValueError('the first allocated policy differs from the common protected policy')
    for phase in PHASES:
        guarded = treatment['scores'][phase]['guarded']
        if (not 0. <= guarded['substitute'] <= guarded['recourse'] <= 1. or not 0. <= guarded['event'] <= 1.
                or guarded['event'] and not treatment['scores'][phase]['active']):
            raise ValueError('the assessed event policy left its executable guard')
    check_audit(treatment['initial_scope'], treatment['initial_proof'], f'initial:{seed}')
    check_scope(treatment, SCOPE_ARMS[1])
    if right is not None:
        check_context(right, CONTEXT_ARMS[1], spec)
        active = live_at(treatment['timeline'], right['finish'])
        check_substitute(dict(right, candidate=right['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
        check_log(panel, treatment, identity, seed, spec, active)
        check_audit(right['scope_audit'], right['proof'], f'repair:{seed}')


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


def report(design, source, output):
    seal = design.lock()
    jobs = matrix(design)['include']
    paths = sorted(source.rglob('*.jsonl.gz'))
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the comparison requires exactly its registered shards')
    cells, receipts = [], []
    for family in design.FAMILIES:
        groups = {law: [] for law in design.regimes(family)}
        for path in (item for item in paths if expected[item.name]['family'] == family):
            shard = expected[path.name]['shard']
            receipt, rows = verified_shard(path, seal)
            receipts.append(dict(family=family, shard=shard, **receipt))
            identities = set(roster(design, family, shard))
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                if identity not in identities:
                    raise ValueError('the report found a duplicate or unregistered draw')
                validate(design.PANEL, row, identity)
                identities.remove(identity)
                groups[identity[1]].append(row)
            if identities:
                raise ValueError('a shard omitted registered draws')
        for law, rows in groups.items():
            cells.extend(design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw'])))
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
