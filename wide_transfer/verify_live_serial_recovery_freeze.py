"""Reproduce the selective sensing and withdrawal service before choosing new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_serial_recovery_transfer_runner as learner
from wide_transfer import live_serial_scope_withdrawal_development as development
from wide_transfer import quality_repair_reserve_study as preceding
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-selective-serial-recovery'
FIXTURE, LOCK = (ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in ('engineering.csv', 'learner-lock.json'))
PRECEDING = 'wide_transfer/quality-repair-reserve-study-verification.json'
ENGINEERING = 2329498, 2329499
CASES = development.CASES
SOURCES = (
    'WIDE_TRANSFER_LIVE_SELECTIVE_SERIAL_RECOVERY_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/verify_live_serial_recovery_freeze.py',
    'wide_transfer/live_serial_recovery_transfer_runner.py',
    'wide_transfer/live_serial_scope_withdrawal_development.py',
    'wide_transfer/observed_serial_scope_timing.py',
    'wide_transfer/live_budgeted_serial_evidence_development.py',
    'wide_transfer/live_directed_serial_evidence_development.py',
    'wide_transfer/directed_serial_evidence_development.py',
    'wide_transfer/checked_serial_readout_development.py',
    'wide_transfer/live_serial_readout_development.py',
    'wide_transfer/sequential_readout_entry.py',
    'wide_transfer/recurrent_failure_budget_development.py',
    'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
    'wide_transfer/guarded-native-requirements.txt',
    FIXTURE.relative_to(ROOT).as_posix(), PRECEDING,
)


def manifest():
    receipt = read_json(ROOT / PRECEDING)
    if (receipt['registration'] != preceding.lock() or receipt['shards'] != 216 or receipt['matched_draws'] != 6912
            or receipt['histories'] != receipt['byte_exact']):
        raise ValueError('the recovery-reserve comparison must finish its independent signed audit')
    return dict(recovery=receipt['registration'], recovery_report=receipt['report_sha256'],
                arms=list(learner.ARMS), cases=[list(case) for case in CASES], engineering=list(ENGINEERING),
                assessment_reserve=learner.ENGINEERING, assessment_first=learner.DRAWS[0],
                assessment_last=learner.DRAWS[-1], shards=learner.SHARDS, namespace=learner.NAMESPACE,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external comparison changed after the learner freeze')
    return file_hash(LOCK)


def evaluate(identity):
    (family, law), draw = identity
    evidence = development.previous.evidence
    panel = evidence.earlier if family == evidence.CORRELATION else evidence.later
    row = learner.evaluate_case(panel.__name__, (family, law, draw))
    values = []
    for arm, trace in row['arms'].items():
        if trace.get('paid_loss') or trace.get('scope_failure'):
            raise ValueError('the reserved history violated the protected evidence scope')
        if family == panel.REFUSAL and (not trace['refused'] or trace['spent'] != 0):
            raise ValueError('the learner must refuse this engineering task at zero cost')
        nominated = {entry['start'] for entry in trace.get('binding_events', ()) if entry.get('directed_nomination')}
        fresh = sum(trial['start'] in nominated and trial['start'] >= row['switch'] and trial['approval']
                    and bool(trial['repair_challenges']) for trial in trace.get('trials', ()))
        values.append(dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'],
                           signature=signature(trace), fresh=fresh, frame_alarms=sum(
                               cause == learner.monitor.ALARM for _, cause in trace.get('alarms', ()))))
    return values


def build(directory, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(evaluate, product(CASES, ENGINEERING)) for row in group]
    main = [row for row in rows if row['arm'] == learner.PRIMARY and row['law'] == 'observation']
    if not any(row['fresh'] for row in main) or not any(row['frame_alarms'] for row in main):
        raise ValueError('exercise newly checked serial operation and structural withdrawal in the reserved suite')
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / FIXTURE.name
    write_csv(output, rows)
    return output


def hosted(directory, workers):
    registration = lock()
    result = build(directory, workers)
    digest = file_hash(result)
    if digest != file_hash(FIXTURE):
        raise ValueError('hosted engineering must reproduce the reserved complete histories')
    count = len(CASES) * len(ENGINEERING)
    write_json(directory / 'learner.json', dict(registration=registration, arms=list(learner.ARMS),
                                                fixture_sha256=digest, histories=count, records=count * len(learner.ARMS)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--seal', action='store_true')
    modes.add_argument('--fixture', type=Path)
    modes.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture is not None:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
