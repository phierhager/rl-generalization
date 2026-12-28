"""Reproduce the numeric response learner and scorer before selecting fresh tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_numeric_transition_pressure_runner as runner
from wide_transfer import live_ordinary_readout_credit_external as disclosed
from wide_transfer.live_additive_recipe_engineering import trace_receipts
from wide_transfer.verify import ROOT


BASE = 'live-numeric-transition-pressure'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{name}' for name in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PREVIOUS = ROOT / 'wide_transfer/live-ordinary-readout-credit-external-verification.json'
DEVELOPMENT = ROOT / f'wide_transfer/{BASE}-development.csv'
SOURCES = (
    'WIDE_TRANSFER_LIVE_NUMERIC_TRANSITION_PRESSURE_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    *(f'wide_transfer/{name}.py' for name in (
        'verify_live_numeric_transition_pressure_freeze', 'live_numeric_transition_pressure_runner',
        'live_numeric_transition_pressure_development', 'live_numeric_transition_response_development',
        'decision_transition_monitor_development', 'public_takeaway_service', 'public_segment_count_transfer',
        'reset_role_evaluation',
        'ordinal_gain_change_development', 'offline_restart_probe_monitor',
        'live_report_group_runner', 'live_ordinary_readout_credit_development',
        'live_recipe_probe_excitation_development', 'matched_pressure_ordinals_development',
        'live_frame_memory_development', 'observation_payoff_binding_live_development',
        'history_return_live_development', 'evidence_selected_control', 'observed_dynamics_service',
        'sequential_readout_entry', 'recurrent_failure_budget_development')),
    *(path.relative_to(ROOT).as_posix() for path in (*FIXTURES, PREVIOUS, DEVELOPMENT)),
)


def cases():
    return tuple((family, law, runner.ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family))


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != disclosed.lock() or prior['shards'] != len(disclosed.matrix())
            or prior['byte_exact'] != prior['histories'] or prior['matched_draws'] != 30_720):
        raise ValueError('require the complete independently verified ordinary numeric report')
    return dict(primary=runner.PRIMARY, previous=prior['registration'], previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={source: file_hash(ROOT / source) for source in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen public-transition service or scorer changed')
    return file_hash(LOCK)


def measure(identity):
    row = runner.evaluate_case(disclosed.__name__, identity)
    return (trace_receipts(row),
            [runner.cell(disclosed, (row,), arm) for arm in runner.ARMS])


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    paths = tuple(output / name.name for name in FIXTURES)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, statistics in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(statistics)
    write_csv(paths[0], histories)
    write_csv(paths[1], cells)
    write_json(paths[2], runner.verdict(disclosed, cells))
    return paths


def hosted(output, workers):
    seal = lock()
    hashes = tuple(map(file_hash, build(output, workers)))
    if hashes != tuple(map(file_hash, FIXTURES)):
        raise ValueError('hosted public-transition service and scorer failed exact reproduction')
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
