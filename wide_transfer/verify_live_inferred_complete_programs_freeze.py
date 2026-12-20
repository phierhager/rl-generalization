"""Freeze the portable public-readback learner before first-assessment selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_complete_program_archive as archive
from wide_transfer import live_inferred_complete_programs as learner
from wide_transfer import live_selective_serial_recovery_external as disclosed
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-inferred-complete-programs'
FIXTURE, LOCK = (ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in ('engineering.csv', 'learner-lock.json'))
PREVIOUS = ROOT / f'wide_transfer/{archive.BASE}-verification.json'
ENGINEERING, ASSESS_ENGINEERING = (2340699, 2340700), 2340799
DRAWS, SHARDS = tuple(range(2340800, 2341312)), 8
CASES = tuple((name, law) for name, nomination in disclosed.NOMINATIONS.items()
              for law in ('stationary', nomination, *archive.ADVERSE)) + tuple(
                  (disclosed.REFUSAL, law) for law in disclosed.regimes(disclosed.REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_LIVE_INFERRED_COMPLETE_PROGRAMS_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/verify_live_inferred_complete_programs_freeze.py',
    'wide_transfer/live_inferred_complete_programs.py', 'wide_transfer/inferred_complete_programs.py',
    'wide_transfer/sparse_command_readback.py', 'wide_transfer/complete_program_archive_repair.py',
    'wide_transfer/interventional_motion.py', 'wide_transfer/evidence_selected_control.py',
    'wide_transfer/envelope_learner.py', 'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt', 'wide_transfer/renewal-readout-native-requirements.txt',
    'wide_transfer/guarded-native-requirements.txt', 'wide_transfer/tests/test_inferred_program_scope.py',
    FIXTURE.relative_to(ROOT).as_posix(),
)


def manifest():
    receipt = read_json(PREVIOUS)
    if (receipt['registration'] != archive.lock() or receipt['shards'] != 80 or receipt['matched_draws'] != 2560
            or receipt['histories'] != receipt['byte_exact'] or not receipt['report']):
        raise ValueError('the full signed archive and readback evaluation must precede the portable freeze')
    return dict(archive=receipt['registration'], report=receipt['report_sha256'], arms=list(learner.ARMS),
                cases=[list(case) for case in CASES], engineering=list(ENGINEERING), assessment_reserve=ASSESS_ENGINEERING,
                assessment_first=DRAWS[0], assessment_last=DRAWS[-1], shards=SHARDS, namespace=learner.NAMESPACE,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the portable learner or its evidence changed after freezing')
    return file_hash(LOCK)


def evaluate(identity):
    (family, law), draw = identity
    row = learner.evaluate(disclosed, (family, law, draw), 'inferred-live-engineering')
    results = []
    for arm, trace in row['arms'].items():
        if trace.get('scope_failure') or trace.get('paid_loss'):
            raise ValueError('the portable service must retain protected capabilities')
        if family == disclosed.REFUSAL and (not trace['refused'] or trace['spent']):
            raise ValueError('the portable correction must refuse unattested scopes before acting')
        fit = [event for event in trace.get('binding_events', ()) if event.get('inferred_readback')]
        offered = {event['start']: event for event in fit if event.get('inferred_nomination')}
        checked = [trial for trial in trace.get('trials', ()) if trial['approval'] and trial['start'] in offered]
        if any(trial['start'] >= row['switch'] and not trial['repair_challenges'] for trial in checked):
            raise ValueError('every new post-edit generic program uses the prescribed independent entry')
        results.append(dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], signature=signature(trace),
                            readback_kinds='/'.join(sorted({step['inferred_readback'] for step in fit})),
                            nominated=len(offered), approvals=len(checked),
                            archives=sum(offered[trial['start']]['inferred_program'].get('archive') == 'offered' for trial in checked),
                            alarms=sum(cause == learner.checks.ALARM for _, cause in trace.get('alarms', ()))))
    return results


def build(output, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(evaluate, product(CASES, ENGINEERING)) for row in group]
    checked = [row for row in rows if row['arm'] == learner.PRIMARY and row['approvals']]
    models = {model for row in checked for model in row['readback_kinds'].split('/')}
    if models != {'MaskReadback', 'AffineReadback'} or not any(row['archives'] for row in checked):
        raise ValueError('the disclosed engineering suite must exercise both readbacks and archive entry')
    output.mkdir(parents=True, exist_ok=True)
    result = output / FIXTURE.name
    write_csv(result, rows)
    return result


def hosted(output, workers):
    registration = lock()
    result = build(output, workers)
    digest = file_hash(result)
    if digest != file_hash(FIXTURE):
        raise ValueError('the hosted trajectories must reproduce all frozen engineering signatures')
    count = len(CASES) * len(ENGINEERING)
    write_json(output / 'learner.json', dict(registration=registration, arms=list(learner.ARMS), histories=count,
                                            fixture_sha256=digest, records=count * len(learner.ARMS)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--seal', action='store_true')
    modes.add_argument('--fixture', type=Path)
    modes.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture is not None:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
