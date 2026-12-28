"""Run the sealed scope-alarm comparison on prospectively registered tasks."""

import argparse
from dataclasses import asdict
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.guarded_study import validate_record
from wide_transfer.guarded_transfer import SCOPE_ALARM
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_validation_study import normalized, validate_assay
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, EXTRA_EPISODES, ORDINARY_ROUNDS, options
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED, OUTER_DRAWS, direction_comparison, verdict
from wide_transfer.scope_monitor_transfer import ARMS
from wide_transfer.scope_shift_monitor import ScopeAudit, ScopeShift, audit_scope


def matrix(design):
    design.lock()
    panel = design.PANEL
    eligible = [family for family, spec in panel.families.items() if spec.qualified]
    if (len(eligible) < 3 or panel.controls != 2 or len(design.DRAWS) != OUTER_DRAWS
            or design.ENGINEERING in design.DRAWS or set(design.SHARDS) != set(panel.families)
            or any(tuple(panel.regimes(family)) != LAWS for family in eligible)):
        raise ValueError('require new mechanisms, all registered laws, two refusals and fresh paired draws')
    jobs = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError('each family needs an exact draw partition')
        jobs.extend(dict(family=family, shard=index) for index in range(count))
    if len(jobs) > 256:
        raise ValueError('the original qualification needs a single hosted matrix')
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def check_audit(audit, proof, seed):
    approved = bool(proof and proof['approved'])
    if (audit is not None) != approved:
        raise ValueError('every approved policy needs the protected withdrawal calibration')
    if audit is not None:
        rng = Random(seed)
        trials = sum(rng.getrandbits(1) for _ in range(proof['audit_episodes']))
        if audit != asdict(audit_scope(trials, audit['withdrawals'])):
            raise ValueError('withdrawal calibration did not use exactly the frozen candidate audit')


def check_scope(record, arm):
    indices = record['withdrawal_trials']
    episodes = record['monitored_episodes']
    if (list(indices) != sorted(set(indices)) or len(indices) != len(record['scope_exits'])
            or any(not 1 <= trial <= episodes for trial in indices)):
        raise ValueError('the withdrawal stream and guarded refusals do not agree')
    indices = set(indices)
    repair = record['repair']
    alarms = record['alarms']
    if len(alarms) > 2 or list(event['trial'] for event in alarms) != sorted({event['trial'] for event in alarms}):
        raise ValueError('the monitoring timeline must retire each lease at most once')
    bounds = (record['initial_scope'], repair and repair['scope_audit'])
    closed = len(alarms)
    if len([bound for bound in bounds if bound is not None]) < closed:
        raise ValueError('the scope stream recorded an alarm without a live audited policy')
    start = 0
    for index, bound in enumerate(bounds):
        if bound is None:
            continue
        alarm = alarms[index] if index < closed else None
        finish = alarm['trial'] if alarm else episodes
        if not start <= finish <= episodes or (alarm is not None and finish <= start):
            raise ValueError('the protected alarm lacked a complete candidate trial')
        monitor = ScopeShift(ScopeAudit(**bound)) if arm == ARMS[1] else None
        consecutive = 0
        for trial in range(start + 1, finish + 1):
            withdrawn = trial in indices
            consecutive = consecutive + 1 if withdrawn else 0
            if alarm and trial == finish and alarm['cause'] == 'raw_loss':
                break
            triggered = monitor.add(withdrawn) if monitor is not None else consecutive >= SCOPE_ALARM
            expected = bool(alarm and trial == finish and alarm['cause'] == 'scope')
            if triggered != expected:
                raise ValueError('an alarm did not follow the registered scope stream')
        start = finish
    if start != episodes:
        raise ValueError('a candidate was served without an audited withdrawal stream')


def check_repair(record, seed, identity):
    repair = record['repair']
    if repair is None:
        return
    assay, screen = repair['assay'], repair['screen']
    if (assay is None) != (repair['primary'] is None):
        raise ValueError('an eligible repair omitted its independent control confirmation')
    if assay is not None:
        validate_assay(assay, identity)
    bank = options(normalized(repair['primary']))
    survivors = tuple(map(normalized, screen['survivors']))
    screened = normalized(repair['screened'])
    expected = (len(bank) + 1) * ORDINARY_ROUNDS + screen['viable'] * CHALLENGE_ROUNDS if bank else 0
    if (not len(bank) == screen['candidates'] or not 0 <= len(survivors) == screen['passed'] <= screen['viable'] <= len(bank)
            or not set(survivors) <= set(bank) or len(set(survivors)) != len(survivors)
            or screen['episodes'] != expected or expected > EXTRA_EPISODES
            or (screened is None) != (not survivors) or (screened is not None and screened not in survivors)
            or repair['candidate'] != (repair['screened'] if assay and assay['supported'] else None)):
        raise ValueError('the original challenge release rule changed')
    check_audit(repair['scope_audit'], repair['proof'], f'repair:{seed}')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or switch != row['switch']
            or clocks != tuple(row['clocks']) or set(arms) != set(ARMS)):
        raise ValueError('the registered cohort identity or clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(item != dict(refused=True, spent=0) for item in arms.values()):
            raise ValueError('the unprotected test executed a command')
        return
    original, calibrated = (arms[arm] for arm in ARMS)
    if any(original[key] != calibrated[key] for key in ('initial_time', 'selected', 'initial_proof', 'initial_scope')):
        raise ValueError('the monitoring arms must share discovery and protected initial evidence')
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the original oracle and reference ranges did not hold')
    for arm, record in arms.items():
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, arm)
        check_repair(record, seed, identity)


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    partitions = design.SHARDS[family]
    if not 0 <= shard < partitions:
        raise ValueError('the shard is outside the registered partition')
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::partitions]
    regimes = design.PANEL.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    with compressed_records(path) as save:
        for identity in product((family,), regimes, draws):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
    write_json(path.with_suffix('.json'), dict(lock=seal, rows=len(draws) * len(regimes), sha256=file_hash(path)))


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
                raise ValueError(f'an unexpected scope-monitor outcome appeared on {identity}')
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            grouped[identity[:2]].append(row)
        if expected:
            raise ValueError(f'missing registered outcomes in {path.name}')
        receipts.append(dict(file=path.name, **receipt))
    for rows in grouped.values():
        rows.sort(key=lambda row: row['draw'])
    cells = [cell for (family, law), rows in grouped.items() for cell in design.PANEL.aggregate(family, law, rows)]
    direction = [case for family, spec in design.PANEL.families.items() if spec.qualified
                 for case in direction_comparison(family, grouped[family, 'dynamics'], grouped[family, MISDIRECTED], design.PANEL.qualifying)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'wrong-fault.csv', direction)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells, direction))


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
    options_ = parser.parse_args()
    registration = import_module(options_.registration)
    if options_.operation == 'matrix':
        print(json.dumps(matrix(registration)))
    elif options_.operation == 'generate':
        generate(registration, options_.family, options_.shard, options_.output, options_.engineering)
    else:
        report(registration, options_.source, options_.output)
