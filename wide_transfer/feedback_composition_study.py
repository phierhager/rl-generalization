"""Replay common protected feedback trials and the two complete policy audits."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.event_timed_study import normalized_event
from wide_transfer.feedback_composition import (
    ARMS, CHALLENGE, COMPARISON, DISCOVERY, FOLLOWUP, MAX_COMMANDS, RESERVE, ROUNDS, append, assignments, choose,
    compile_program, cutoff, followup_program, nominate, restore_trial, screen, select,
)
from wide_transfer.feedback_composition_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, verdict
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.triggered_audit_transfer import PHASES


def normalized_program(program):
    if not followup_program(program):
        return normalized_event(program)
    plan, (_, previous, start, rules) = program
    parent, tail = normalized_event((plan, previous))
    return parent, (FOLLOWUP, tail, start, tuple(map(tuple, rules)))


def check_trace(record, horizon):
    observation, trace, raw = record
    if (type(observation) is not int or not 0. <= raw <= 1. or not 1 <= len(trace) <= horizon
            or any(remaining != horizon - age or type(action) is not int or type(outcome[0]) is not int
                   or not 0. <= outcome[1] <= 1. or outcome[3] is not (age == len(trace) - 1)
                   for age, (remaining, action, outcome) in enumerate(trace))):
        raise ValueError('feedback evidence needs a complete bounded episode')


def check_screen(panel, record, identity, seed, arm, lease):
    repair, budget = record['repair'], record['budget']
    parent, start, evidence = (repair[key] for key in ('parent', 'feedback_start', 'feedback'))
    horizon, floor = panel.families[identity[0]].horizon, panel.families[identity[0]].baseline
    cap, finish = horizon + 1, budget['fit_finished']
    eligible = parent is not None and cutoff(parent) < horizon - 1 and start + RESERVE * cap <= budget['fit_deadline']
    if not repair['event_start'] <= start <= finish or (evidence is not None) != eligible:
        raise ValueError('the feedback screen changed its metered eligibility')
    if evidence is None:
        if start != finish:
            raise ValueError('an absent follow-up screen used interactions')
    else:
        discovery, log, comparison, challenge = (evidence[key] for key in ('discovery', 'log', 'comparison', 'challenge'))
        for trial in (*discovery, *(item[1] for item in log)):
            check_trace(trial, horizon)
        if len(discovery) != DISCOVERY or evidence['start'] != cutoff(parent):
            raise ValueError('the follow-up screen needs the same post-intervention context')
        native = panel.construct(identity[0], identity[1], 0, f'feedback-replay:{seed}')
        try:
            reference = DeadlineController(panel.reference(native))
            base = compile_program(reference, parent, horizon)
            cues = nominate(discovery, base, evidence['start'])
            commands = sorted(set(native.interface.protected) - {native.interface.fallback})[:MAX_COMMANDS]
        finally:
            native.close()
        options = tuple((cue, command) for cue in cues for command in commands)
        policies = (base, *(compile_program(reference, append(parent, evidence['start'], (option,)), horizon)
                            for option in options))
        expected = assignments(len(policies), ROUNDS, f'feedback-screen:{seed}') if options else ()
        if (not all(follows(base, restore_trial(trial)) for trial in discovery)
                or tuple(evidence['cues']) != cues or tuple(map(tuple, evidence['options'])) != options
                or tuple(item[0] for item in log) != expected or any(type(item[0]) is not int for item in log)):
            raise ValueError('failed to replay the frozen cue bank and protected assignment')
        estimates = screen(policies, log, mean(trial[-1] for trial in discovery))
        corrections = choose(options, estimates, floor)
        tested = 1 + len(corrections) if corrections else 0
        episodes = len(discovery) + len(log) + sum(map(len, comparison)) + sum(map(len, challenge))
        if (estimates != {name: tuple(values) for name, values in evidence['estimates'].items()}
                or tuple(map(tuple, evidence['corrections'])) != corrections or len(comparison) != tested
                or len(challenge) != len(corrections) or any(len(values) != COMPARISON for values in comparison)
                or any(len(values) != CHALLENGE for values in challenge)
                or not all(0. <= value <= 1. for trials in (*comparison, *challenge) for value in trials)
                or not episodes <= finish - start == evidence['interactions'] <= min(episodes, RESERVE) * cap):
            raise ValueError('feedback composition or ordinary and challenge charges failed replay')
    expected = normalized_program(select(parent, evidence, arm, floor))
    if normalized_program(repair['candidate']) != expected or lease is not None and normalized_program(lease[0]) != expected:
        raise ValueError('the protected audit evaluated a different feedback controller')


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
                  'event_evidence', 'parent', 'feedback_start', 'feedback', 'context')
        if any(original[key] != composed[key] for key in common):
            raise ValueError('both arms must share all evidence through the follow-up screen')
    if (original is None or original['candidate'] == composed['candidate']) and left != right:
        raise ValueError('the choice of arm changed equal executable proposals')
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
        validate_record(dict(record, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
        for phase in PHASES:
            score = record['scores'][phase]['guarded']
            if (not 0. <= score['double_followup'] <= 1. or not score['double_followup'] <= score['followup'] <= 2.
                    or (arm == ARMS[0] and score['double_followup'] != 0.)):
                raise ValueError('the fresh assessment left the executable feedback cap')
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        repair = record['repair']
        if repair is not None:
            check_context(repair, CONTEXT_ARMS[1], spec)
            check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
            parent = dict(record, repair=dict(repair, candidate=repair['parent']),
                          budget=dict(record['budget'], fit_finished=repair['feedback_start']))
            check_event_log(panel, parent, identity, seed, spec, None)
            check_screen(panel, record, identity, seed, arm, live_at(record['timeline'], repair['finish']))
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
