"""Replay the registered comparison of separate and shared event evidence."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_study import check_event, normalized_event
from wide_transfer.shared_event_evaluation import verdict
from wide_transfer.event_timed_repair import ARMS as EVENT_ARMS, CHALLENGE_EPISODES, DISCOVERY_EPISODES, RESERVE, SCREEN_EPISODES
from wide_transfer.event_timed_repair import search_window, select
from wide_transfer.shared_event_log import ARMS, assignments, best, estimate, logger_bank
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.repair_validation_study import normalized
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope, matrix
from wide_transfer.triggered_audit_transfer import PHASES


def check_shared(panel, record, identity, seed, spec, lease):
    repair, budget = record['repair'], record['budget']
    prior, start, evidence = (repair[key] for key in ('scheduled', 'event_start', 'event_evidence'))
    cap, finish = spec.horizon + 1, budget['fit_finished']
    span = search_window(prior, spec.horizon)
    if not repair['start'] <= start <= finish or (evidence is not None) != (
            span is not None and start + RESERVE * cap <= budget['fit_deadline']):
        raise ValueError('shared logging changed the fitting charge or eligibility')
    if evidence is None:
        if start != finish:
            raise ValueError('an unavailable marker fit charged interactions')
    else:
        paths, baseline, log, challenged = (evidence[key] for key in ('paths', 'baseline', 'log', 'challenged'))
        if (tuple(evidence['window']) != span or len(paths) != DISCOVERY_EPISODES
                or any(len(path) > spec.horizon or any(type(token) is not int for token in path)
                       for path in (*paths, *(entry[1] for entry in log)))):
            raise ValueError('the shared log omitted its complete public paths')
        native = panel.construct(identity[0], identity[1], 0, f'marker-bank:{seed}')
        try:
            reference = DeadlineController(panel.reference(native))
            patterns, policies = logger_bank(reference, prior[0], spec.horizon, paths, span)
        finally:
            native.close()
        if (tuple(map(tuple, evidence['patterns'])) != patterns
                or len(baseline) != (SCREEN_EPISODES if patterns else 0)
                or tuple(entry[0] for entry in log) != assignments(seed, len(patterns))
                or any(type(entry[0]) is not int for entry in log)
                or any(not 0. <= value <= 1. for value in (*baseline, *challenged, *(entry[2] for entry in log)))):
            raise ValueError('the shared log changed the eligible bank, assignment or return envelope')
        predicted = estimate(policies, log, spec.horizon)
        winner = best(baseline, predicted, spec.baseline)
        episodes = len(paths) + len(baseline) + len(log) + len(challenged)
        if (predicted != {key: tuple(values) for key, values in evidence['estimates'].items()}
                or winner != evidence['winner'] or len(challenged) != (CHALLENGE_EPISODES if winner is not None else 0)
                or not episodes <= finish - start == evidence['interactions'] <= min(episodes, RESERVE) * cap):
            raise ValueError('shared event matching or charges failed independent replay')
    expected = normalized_event(select(prior, evidence, EVENT_ARMS[1], spec.baseline))
    if normalized_event(repair['candidate']) != expected or lease is not None and normalized_event(lease[0]) != expected:
        raise ValueError('the independent audit scored a different learned stopping rule')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the matched cohort or assessment clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('an unprotected task issued commands')
        return
    first, second = (arms[arm] for arm in ARMS)
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    if any(first[key] != second[key] for key in shared) or first['alarms'][:1] != second['alarms'][:1]:
        raise ValueError('the first alarm and initial protected evidence must be paired')
    left, right = (record['repair'] for record in (first, second))
    if (left is None) != (right is None):
        raise ValueError('both arms must receive the same metered evidence')
    if left is None or left['event_evidence'] is None:
        if first != second:
            raise ValueError('shared logging changed an outcome without a common event screen')
    else:
        shared_repair = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled',
                         'event_start', 'context')
        if any(left[key] != right[key] for key in shared_repair):
            raise ValueError('the two arms differ before obtaining the event log')
        left_evidence, right_evidence = (repair['event_evidence'] for repair in (left, right))
        inputs = ('paths', 'window', 'baseline')
        if right_evidence is None or any(left_evidence[key] != right_evidence[key] for key in inputs):
            raise ValueError('both arms must use the same marker discovery and scheduled trials')
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the registered reference or feasible witness left its payoff bounds')
    for arm, record in arms.items():
        check_budget(record, ADMISSION_ARMS[1], spec.horizon + 1)
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        initial = live_at(record['timeline'], record['initial_time'])
        if initial is not None and normalized_event(initial[0]) != (normalized(record['selected']), None):
            raise ValueError('the original lease did not use the common protected proposal')
        for phase in PHASES:
            guarded = record['scores'][phase]['guarded']
            if (not 0. <= guarded['substitute'] <= guarded['recourse'] <= 1. or not 0. <= guarded['event'] <= 1.
                    or guarded['event'] and not record['scores'][phase]['active']):
                raise ValueError('the assessment changed the certified repair rule')
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        repair = record['repair']
        if repair is not None:
            check_context(repair, CONTEXT_ARMS[1], spec)
            active = live_at(record['timeline'], repair['finish'])
            check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
            if arm == ARMS[0]:
                check_event(record, EVENT_ARMS[1], spec, active)
            else:
                check_shared(panel, record, identity, seed, spec, active)
            check_audit(repair['scope_audit'], repair['proof'], f'repair:{seed}')


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    partitions = design.SHARDS[family]
    if not 0 <= shard < partitions:
        raise ValueError('the shard is outside the registered partition')
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::partitions]
    laws = design.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    with compressed_records(path) as save:
        for identity in product((family,), laws, draws):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=len(laws) * len(draws)))


def report(design, source, output):
    seal = design.lock()
    jobs = matrix(design)['include']
    paths = sorted(source.rglob('*.jsonl.gz'))
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the comparison requires exactly its registered shards')
    groups = {(family, law): [] for family in design.FAMILIES for law in design.regimes(family)}
    receipts = []
    for path in paths:
        job = expected[path.name]
        family, shard = job['family'], job['shard']
        receipt, records = verified_shard(path, seal)
        identities = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        receipts.append(dict(family=family, shard=shard, **receipt))
        for row in records:
            identity = (row['family'], row['regime'], row['draw'])
            if identity not in identities:
                raise ValueError('a draw is duplicated or outside its registered shard')
            validate(design.PANEL, row, identity)
            identities.remove(identity)
            groups[identity[:2]].append(row)
        if identities:
            raise ValueError('a shard omitted registered draws')
    cells = [cell for (family, law), rows in groups.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))]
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
