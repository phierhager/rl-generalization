"""Authenticate the unchanged live transport learner and external scorer before new tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_action_memory_report as preceding
from wide_transfer import live_action_memory_runner as runner
from wide_transfer.verify import ROOT


BASE = 'live-action-memory'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = preceding.FIXTURE
VERIFICATION = 'wide_transfer/live-action-memory-development-verification.json'
SCORER_CELLS = ROOT / f'wide_transfer/{BASE}-engineering-cells.csv'
SCORER_VERDICT = ROOT / f'wide_transfer/{BASE}-engineering-verdict.json'
SOURCES = ('WIDE_TRANSFER_LIVE_ACTION_MEMORY_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/live_action_memory_runner.py', 'wide_transfer/live_frame_memory_runner.py',
           'wide_transfer/live_report_group_runner.py', 'wide_transfer/verify_live_action_memory_freeze.py',
           FIXTURE.relative_to(ROOT).as_posix(), SCORER_CELLS.relative_to(ROOT).as_posix(),
           SCORER_VERDICT.relative_to(ROOT).as_posix(), VERIFICATION)
design = runner.learner.fixed.disclosed


def manifest():
    source = read_json(ROOT/VERIFICATION)
    previous = preceding.lock()
    cases = tuple(runner.learner.roster(runner.learner.ENGINEERING))
    if (source['registration'] != previous or source['exact_replays'] != len(runner.learner.DRAWS)+1
            or source['engineering_records'] != len(cases)*len(runner.ARMS)):
        raise ValueError('authenticate the completed live comparison before freezing another external panel')
    return dict(primary=runner.PRIMARY, disclosed=previous, engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={path: file_hash(ROOT/path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen live action-memory learner or scorer changed')
    return file_hash(LOCK)


def check_score(family_law):
    family, law = family_law
    row = runner.evaluate_case(design.__name__, (family, law, runner.ENGINEERING))
    return [runner.cell(design, (row,), arm) for arm in runner.ARMS]


def scoreboard(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        conditions = [(family, law) for family in design.FAMILIES for law in design.regimes(family)]
        cells = [row for rows in pool.map(check_score, conditions) for row in rows]
    cells_path = output/SCORER_CELLS.name
    verdict_path = output/SCORER_VERDICT.name
    write_csv(cells_path, cells)
    write_json(verdict_path, runner.verdict(design, cells))
    return cells_path, verdict_path


def hosted(output, workers):
    sealed = lock()
    cases = tuple(runner.learner.roster(runner.learner.ENGINEERING))
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(runner.learner.evaluate, cases) for row in group]
    fixture = output/'engineering.csv'
    write_csv(fixture, rows)
    cells, verdict = scoreboard(output, workers)
    if any(file_hash(measured)!=file_hash(expected) for measured, expected in
           ((fixture,FIXTURE), (cells,SCORER_CELLS), (verdict,SCORER_VERDICT))):
        raise ValueError('the hosted learner must reproduce every matched engineering trace and scoring fixture')
    write_json(output/'learner.json', dict(learner=sealed, primary=runner.PRIMARY, histories=len(cases),
                                           arm_records=len(rows), engineering_sha256=file_hash(fixture),
                                           score_sha256=file_hash(cells), verdict_sha256=file_hash(verdict)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
    operation.add_argument('--scoreboard', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.scoreboard:
        scoreboard(args.scoreboard, args.workers)
    else:
        hosted(args.output, args.workers)
