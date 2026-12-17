"""Reproduce and seal the equal-slot archive learner before selecting new tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_numeric_archive_screen_runner as runner
from wide_transfer import live_unpaired_public_chart_external as previous
from wide_transfer import live_numeric_transition_pressure_external as disclosed
from wide_transfer import verify_live_unpaired_public_chart_freeze as previous_learner
from wide_transfer.live_additive_recipe_engineering import trace_receipts
from wide_transfer.verify import ROOT


BASE = 'live-numeric-archive-screen'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PREVIOUS = ROOT / 'wide_transfer/live-unpaired-public-chart-external-verification.json'
DEVELOPMENT = ROOT / f'wide_transfer/{BASE}-development.csv'
SOURCES = (
    'WIDE_TRANSFER_LIVE_NUMERIC_ARCHIVE_SCREEN_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    *(f'wide_transfer/{name}.py' for name in (
        'verify_live_numeric_archive_screen_freeze', 'live_numeric_archive_screen_runner',
        'live_numeric_archive_screen_development', 'live_archived_numeric_chart_development',
        'archived_numeric_chart_transport_development', 'cost_matched_numeric_chart_transport_development')),
    *previous_learner.SOURCES,
    *previous.SOURCES,
    *(path.relative_to(ROOT).as_posix() for path in (*FIXTURES, PREVIOUS, DEVELOPMENT)),
)


def cases():
    original = tuple((disclosed.__name__, (family, law, runner.ENGINEERING))
                     for family in disclosed.FAMILIES for law in disclosed.regimes(family))
    readouts = runner.learners.prior.build.pulse.readouts
    extra = tuple((readouts.FAMILIES[family].__name__, (family, 'observation', runner.ENGINEERING))
                  for family in (readouts.CONVEYOR, readouts.TRAP))
    return original + extra


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != previous.lock() or prior['shards'] != len(previous.matrix())
            or prior['byte_exact'] != prior['histories'] or prior['matched_draws'] != len(previous.DRAWS) * 30):
        raise ValueError('require the complete and independently checked unpaired-chart study')
    return dict(primary=runner.PRIMARY, previous=prior['registration'], previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={source: file_hash(ROOT / source) for source in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen archive learner or scorer changed')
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
        raise ValueError('hosted archive learner and scorer differ from the frozen fixtures')
    write_json(output / 'learner.json', dict(learner=seal, primary=runner.PRIMARY, histories=len(cases()),
                                            arm_records=len(cases()) * len(runner.ARMS), engineering_sha256=hashes[0],
                                            score_sha256=hashes[1], verdict_sha256=hashes[2]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seal', action='store_true')
    mode.add_argument('--fixture', type=Path)
    mode.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
