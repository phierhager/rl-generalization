"""Replay the locked complete-repair and challenge-scope comparison."""

import argparse
from dataclasses import asdict
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.challenge_assay import measure
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.relevant_challenge import ARMS, SECONDARY_PAIRS, complete, decide, secondary_control
from wide_transfer.relevant_challenge_evaluation import verdict
from wide_transfer.repair_challenge_validation import ASSAY_ALPHA, probes
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, ORDINARY_ROUNDS, options
from wide_transfer.repair_validation_study import normalized, validate_assay
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope, matrix


def check_secondary(result):
    increased, decreased = result['challenge_only'], result['ordinary_only']
    if not (type(increased) is type(decreased) is int and min(increased, decreased) >= 0
            and increased + decreased <= SECONDARY_PAIRS):
        raise ValueError('the matched challenge was outside its independent confirmation')
    neither = [False] * (SECONDARY_PAIRS - increased - decreased)
    ordinary = [False] * increased + [True] * decreased + neither
    challenge = [True] * increased + [False] * decreased + neither
    if result != asdict(measure(ordinary, challenge, ASSAY_ALPHA)):
        raise ValueError('the direction-specific challenge calculation did not reproduce')


def check_screen(repair, arm, spec, identity):
    screen = repair['screen']
    primary, assay = normalized(repair['primary']), repair['assay']
    if (assay is None) != (primary is None) or assay != screen['global_assay']:
        raise ValueError('every screened repair requires its independent positive control')
    if primary is None:
        if (any(screen[key] for key in ('base_options', 'available', 'controls', 'bank', 'episodes', 'interactions'))
                or screen['secondary'] is not None or screen['reference_mean'] is not None):
            raise ValueError('an empty repair reported an active comparison')
    else:
        validate_assay(assay, identity)
        base = options(primary)
        available = tuple(map(tuple, screen['available']))
        if (sorted(set(available)) != list(available)
                or any(not 0 <= age < spec.horizon or type(command) is not int for age, command in available)):
            raise ValueError('the completion used unregistered decision slots')
        extra = complete(primary, base, available)
        bank = base if extra is None or extra in base else (*base, extra)
        controls = probes(dict.fromkeys(available, True))
        global_control = normalized(assay['control'])
        if (controls != tuple(map(normalized, screen['controls'])) or global_control not in (*controls, None)
                or len(controls) != assay['probes'] or (global_control is None) != (not controls)
                or len(base) != screen['base_options'] or bank != tuple(normalized(entry['plan']) for entry in screen['bank'])):
            raise ValueError('the reported bank differs from the protected nominations')
        secondary = secondary_control(bank, available, controls, global_control)
        reported = screen['secondary']
        if (reported is None) != (secondary is None) or reported and normalized(reported['control']) != secondary:
            raise ValueError('the independent directional confirmation used a different control')
        if reported is not None:
            check_secondary(reported['result'])
        if not spec.baseline <= screen['reference_mean'] <= 1.:
            raise ValueError('the matched screening reference fell below its floor')
        viable = 0
        for entry in screen['bank']:
            challenge = entry['challenge_min']
            valid = entry['minimum'] >= spec.baseline and entry['mean'] > screen['reference_mean']
            if (not 0. <= entry['minimum'] <= entry['mean'] <= 1. or valid != (challenge is not None)
                    or challenge is not None and not 0. <= challenge <= 1.):
                raise ValueError('the complete rollout screen was not evaluated as prescribed')
            viable += valid
        episodes = (len(bank) + 1) * ORDINARY_ROUNDS + viable * CHALLENGE_ROUNDS
        charged = episodes + assay['episodes'] + (2 * SECONDARY_PAIRS if reported else 0)
        if screen['episodes'] != episodes or not charged <= screen['interactions'] <= charged * (spec.horizon + 1):
            raise ValueError('the common comparison exceeded its protected allowance')
    if repair['candidate'] != decide(screen, arm, spec.baseline):
        raise ValueError('the released candidate disagrees with the decision-matched evidence')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or switch != row['switch']
            or clocks != tuple(row['clocks']) or set(arms) != set(ARMS)):
        raise ValueError('the paired cohort or recovery clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(outcome != dict(refused=True, spent=0) for outcome in arms.values()):
            raise ValueError('an unprotected control issued commands')
        return
    original = arms[ARMS[0]]
    first_repair = original['repair']
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the declared reference and witness ranges changed')
    for arm, record in arms.items():
        repair = record['repair']
        if (any(record[key] != original[key] for key in ('initial_time', 'selected', 'initial_proof', 'initial_scope'))
                or record['alarms'][:1] != original['alarms'][:1] or (repair is None) != (first_repair is None)):
            raise ValueError('the arms used different evidence before withdrawal')
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        if repair is not None:
            if any(repair[key] != first_repair[key] for key in ('start', 'selection', 'primary', 'context', 'screen')):
                raise ValueError('the arms must use exactly the same protected evidence')
            check_context(repair, CONTEXT_ARMS[1], spec)
            check_screen(repair, arm, spec, identity)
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
    write_json(path.with_suffix('.json'), dict(lock=seal, rows=len(draws) * len(laws), sha256=file_hash(path)))


def report(design, source, output):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError('the report requires every original qualification shard exactly once')
    grouped = {(family, law): [] for family in design.SHARDS for law in design.regimes(family)}
    receipts = []
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ('family', 'shard'))
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            if identity not in expected:
                raise ValueError(f'an unexpected conditional repair outcome appeared on {identity}')
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            grouped[identity[:2]].append(row)
        if expected:
            raise ValueError(f'missing registered outcomes in {path.name}')
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for (family, law), rows in grouped.items()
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
