"""Authenticate the live recipe learner and scorer before selecting held-out mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import live_additive_recipe_runner as runner
from wide_transfer import protected_additive_recipe_report as preceding
from wide_transfer.verify import ROOT


BASE = 'live-additive-recipe'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SCORER = ROOT / f'wide_transfer/{BASE}-engineering-cells.csv'
VERDICT = ROOT / f'wide_transfer/{BASE}-engineering-verdict.json'
PRIOR = ROOT / f'wide_transfer/{preceding.BASE}-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_ADDITIVE_RECIPE_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/checked_additive_recipe.py', 'wide_transfer/live_additive_recipe_engineering.py',
           'wide_transfer/live_additive_recipe_runner.py', 'wide_transfer/live_action_memory_runner.py',
           'wide_transfer/live_frame_memory_runner.py', 'wide_transfer/live_report_group_runner.py',
           'wide_transfer/verify_live_additive_recipe_freeze.py',
           *(path.relative_to(ROOT).as_posix() for path in (FIXTURE, SCORER, VERDICT, PRIOR)))


def choices():
    return tuple(preceding.study.roster(runner.learner.ENGINEERING))


def manifest():
    prior = read_json(PRIOR)
    registered = preceding.lock()
    if (prior['registration'] != registered or prior['exact_replays'] != len(preceding.study.DRAWS) + 1
            or prior['records'] != 7680 or prior['engineering_records'] != 120):
        raise ValueError('require the independently verified protected comparison before freezing live transfer')
    return dict(primary=runner.PRIMARY, previous=registered, previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed live recipe learner or scorer changed')
    return file_hash(LOCK)


def measure(identity):
    row = runner.learner.compare(disclosed, identity)
    traces = runner.learner.trace_receipts(row)
    return traces, [runner.cell(disclosed, (row,), arm) for arm in runner.ARMS]


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    traces, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for measured, scored in pool.map(measure, choices()):
            traces.extend(measured)
            cells.extend(scored)
    history, scores, verdict = (output / path.name for path in (FIXTURE, SCORER, VERDICT))
    write_csv(history, traces)
    write_csv(scores, cells)
    write_json(verdict, runner.verdict(disclosed, cells))
    return history, scores, verdict


def hosted(output, workers):
    registration = lock()
    history, scores, verdict = build(output, workers)
    if any(file_hash(local) != file_hash(expected)
           for local, expected in zip((history, scores, verdict), (FIXTURE, SCORER, VERDICT), strict=True)):
        raise ValueError('hosted engineering traces and scorer cells must match the local freeze')
    histories = len(choices())
    write_json(output / 'learner.json', dict(learner=registration, primary=runner.PRIMARY, histories=histories,
                                             arm_records=histories * len(runner.ARMS), engineering_sha256=file_hash(history),
                                             score_sha256=file_hash(scores), verdict_sha256=file_hash(verdict)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--fixture', type=Path)
    operation.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    if options.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif options.fixture:
        build(options.fixture, options.workers)
    else:
        hosted(options.output, options.workers)
