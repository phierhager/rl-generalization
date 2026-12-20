"""Authenticate the unchanged ordered learner before selecting external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_inferred_complete_programs_external as disclosed
from wide_transfer import live_ordered_program_development as development
from wide_transfer import live_ordered_program_transfer_runner as runner
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'live-ordered-program-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-learner-engineering.json'
PARENT = ROOT / f'wide_transfer/{development.BASE}-verification.json'
ENGINEERING = 2342998
CASES = tuple((family, law, ENGINEERING) for family in development.FAMILIES for law in development.regimes(family))
SOURCES = ('WIDE_TRANSFER_LIVE_ORDERED_PROGRAM_TRANSFER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/live_ordered_program_transfer_runner.py', 'wide_transfer/verify_live_ordered_program_transfer_freeze.py',
           'wide_transfer/evidence_selected_qualification.py', 'wide_transfer/live_action_memory_external_tasks.py',
           'wide_transfer/objective_witness_transport.py', 'wide_transfer/public_cue_transfer_external_panel.py',
           FIXTURE.relative_to(ROOT).as_posix())


def previous_report():
    proof = read_json(PARENT)
    if (proof['registration'] != development.lock() or proof['shards'] != len(development.matrix())
            or proof['matched_draws'] != 4608 or proof['histories'] != proof['byte_exact'] or not proof['report']):
        raise ValueError('the ordered learner freeze requires the complete verified development outcome')
    return proof


def manifest():
    parent = previous_report()
    if len(CASES) != 18 or len(set(CASES)) != len(CASES) or ENGINEERING in runner.DRAWS:
        raise ValueError('separate all engineering fixtures from the frozen assessment draws')
    return dict(parent=parent['registration'], parent_report=parent['report_sha256'], arms=list(runner.ARMS),
                first_draw=runner.DRAWS[0], last_draw=runner.DRAWS[-1], shards=runner.SHARDS, reserved=runner.ENGINEERING,
                sources={file: file_hash(ROOT / file) for file in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external learner or its scoring settings changed after the freeze')
    return file_hash(LOCK)


def collect(workers):
    previous_report()
    case = partial(runner.evaluate_case, disclosed.__name__)
    signatures = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for identity, row in zip(CASES, pool.map(case, CASES), strict=True):
            if (row['family'], row['law'], row['draw']) != identity or set(row['arms']) != set(runner.ARMS):
                raise ValueError('engineering must execute the complete frozen learner roster')
            signatures[f'{identity[0]}:{identity[1]}'] = signature(row)
            for trace in row['arms'].values():
                if trace.get('paid_loss') or trace.get('scope_failure'):
                    raise ValueError('engineering must retain the original protected scope')
                if identity[0] == disclosed.REFUSAL and (not trace.get('refused') or trace['spent']):
                    raise ValueError('engineering refusal must precede data acquisition')
    return signatures


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('seal')
    fixture, verify = commands.add_parser('fixture'), commands.add_parser('verify')
    for command in (fixture, verify):
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.action == 'seal':
        write_json(LOCK, manifest())
        print(lock())
    elif args.action == 'fixture':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, collect(args.workers))
    else:
        registration = lock()
        replay = collect(args.workers)
        if replay != read_json(FIXTURE):
            raise ValueError('hosted learner receipts differ from the reserved engineering fixture')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(registration=registration, fixture_sha256=file_hash(FIXTURE), arms=list(runner.ARMS),
                                     histories=len(CASES), records=len(CASES) * len(runner.ARMS)))


if __name__ == '__main__':
    main()
