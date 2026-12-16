"""Verify the unpaired observation repair learner on disclosed evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_numeric_transition_pressure_external as disclosed
from wide_transfer import live_unpaired_public_chart_runner as runner
from wide_transfer import verify_live_numeric_transition_pressure_freeze as baseline
from wide_transfer.live_additive_recipe_engineering import trace_receipts
from wide_transfer.verify import ROOT


BASE = 'live-unpaired-public-chart'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{name}' for name in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PREVIOUS = ROOT / 'wide_transfer/live-numeric-transition-pressure-external-verification.json'
DEVELOPMENT = ROOT / f'wide_transfer/{BASE}-development.csv'
SOURCES = (
    'WIDE_TRANSFER_LIVE_UNPAIRED_PUBLIC_CHART_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'confirmatory/study.py',
    *(f'wide_transfer/{name}.py' for name in (
        'verify_live_unpaired_public_chart_freeze', 'live_unpaired_public_chart_runner',
        'live_unpaired_public_chart_development', 'unpaired_public_chart_development',
        'public_pulse_chart_development', 'causal_readout_return_development',
        'ordinary_readout_credit_development', 'command_readout_evidence_development',
        'recipe_probe_excitation_development', 'additive_return_transition_development',
        'terminal_reward_direction_development', 'observed_dynamics_service',
        'live_ordinary_readout_credit_development')),
    *baseline.SOURCES,
    *(path.relative_to(ROOT).as_posix() for path in (*FIXTURES, PREVIOUS, DEVELOPMENT)),
)


def cases():
    first = tuple((disclosed.__name__, (family, law, runner.ENGINEERING))
                  for family in disclosed.FAMILIES for law in disclosed.regimes(family))
    readout = runner.learner.pulse.readouts
    additional = tuple((readout.FAMILIES[family].__name__, (family, 'observation', runner.ENGINEERING))
                       for family in (readout.CONVEYOR, readout.TRAP))
    return first + additional


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != disclosed.lock() or prior['shards'] != len(disclosed.matrix())
            or prior['byte_exact'] != prior['histories'] or prior['matched_draws'] != 30_720):
        raise ValueError('require the complete independently verified transition-pressure report')
    return dict(primary=runner.PRIMARY, previous=prior['registration'], previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={source: file_hash(ROOT / source) for source in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen unpaired repair learner or scorer changed')
    return file_hash(LOCK)


def measure(case):
    module, identity = case
    row = runner.evaluate_case(module, identity)
    cells = [runner.cell(disclosed, (row,), arm) for arm in runner.ARMS] if module == disclosed.__name__ else []
    return trace_receipts(row), cells


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, statistics in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(statistics)
    paths = tuple(output / path.name for path in FIXTURES)
    write_csv(paths[0], histories)
    write_csv(paths[1], cells)
    write_json(paths[2], runner.verdict(disclosed, cells))
    return paths


def hosted(output, workers):
    seal = lock()
    hashes = tuple(map(file_hash, build(output, workers)))
    if hashes != tuple(map(file_hash, FIXTURES)):
        raise ValueError('hosted unpaired repair learner and scorer failed exact reproduction')
    write_json(output / 'learner.json', dict(learner=seal, primary=runner.PRIMARY, histories=len(cases()),
                                            arm_records=len(cases()) * len(runner.ARMS), engineering_sha256=hashes[0],
                                            score_sha256=hashes[1], verdict_sha256=hashes[2]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seal', action='store_true')
    mode.add_argument('--fixture', type=Path)
    mode.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
