"""Seal the targeted scout and scorer on disclosed histories before family selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import live_additive_recipe_external as previous
from wide_transfer import live_recipe_excitation_runner as runner
from wide_transfer.live_action_memory_external_tasks import DepthEngraving, ENGRAVE
from wide_transfer.verify import ROOT


BASE = 'live-recipe-excitation'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
HISTORIES = ROOT / f'wide_transfer/{BASE}-engineering.csv'
CELLS = ROOT / f'wide_transfer/{BASE}-engineering-cells.csv'
VERDICT = ROOT / f'wide_transfer/{BASE}-engineering-verdict.json'
PREVIOUS = ROOT / 'wide_transfer/live-additive-recipe-external-verification.json'
DEVELOPMENT = ROOT / 'wide_transfer/live-recipe-probe-excitation-engineering.csv'
SOURCES = ('WIDE_TRANSFER_LIVE_RECIPE_EXCITATION_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/checked_additive_recipe.py', 'wide_transfer/live_additive_recipe_engineering.py',
           'wide_transfer/recipe_probe_excitation_development.py', 'wide_transfer/live_recipe_probe_excitation_development.py',
           'wide_transfer/live_recipe_excitation_runner.py', 'wide_transfer/live_additive_recipe_runner.py',
           'wide_transfer/verify_live_recipe_excitation_freeze.py',
           *(path.relative_to(ROOT).as_posix() for path in (HISTORIES, CELLS, VERDICT, PREVIOUS, DEVELOPMENT)))


def cases():
    ordinary = [(0, (family, law, runner.learner.service.ENGINEERING), True)
                for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    extra = [(translation, (ENGRAVE, 'observation', draw), False)
             for translation, draw in ((1, 2300978), (1, 2300982), (2, 2300980), (2, 2300985), (2, 2300986))]
    return tuple(ordinary + extra)


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != previous.lock() or prior['shards'] != len(previous.matrix())
            or prior['byte_exact'] != prior['histories'] or prior['matched_draws'] != 30_720):
        raise ValueError('require the complete independently verified predecessor report')
    return dict(primary=runner.PRIMARY, previous=prior['registration'], previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen targeted learner or scoring inputs changed')
    return file_hash(LOCK)


def measure(case):
    translation, identity, score = case
    namespace = runner.learner.NAMESPACE if translation else runner.NAMESPACE
    offset = DepthEngraving.offset + translation * (DepthEngraving.modulus // 4)
    with patch.object(DepthEngraving, 'offset', offset):
        row = runner.learner.paired(disclosed, identity, namespace)
    histories = [dict(result, translation=translation) for result in runner.learner.service.trace_receipts(row)]
    cells = [runner.cell(disclosed, (row,), arm) for arm in runner.ARMS] if score else []
    return histories, cells


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, measurements in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(measurements)
    files = tuple(output / path.name for path in (HISTORIES, CELLS, VERDICT))
    write_csv(files[0], histories)
    write_csv(files[1], cells)
    write_json(files[2], runner.verdict(disclosed, cells))
    return files


def hosted(output, workers):
    seal = lock()
    reproduced = build(output, workers)
    hashes = tuple(map(file_hash, reproduced))
    if hashes != tuple(map(file_hash, (HISTORIES, CELLS, VERDICT))):
        raise ValueError('the hosted learner and scoring traces did not reproduce the freeze')
    write_json(output / 'learner.json', dict(learner=seal, primary=runner.PRIMARY, histories=len(cases()),
                                            arm_records=len(cases()) * len(runner.ARMS), engineering_sha256=hashes[0],
                                            score_sha256=hashes[1], verdict_sha256=hashes[2]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--seal', action='store_true')
    action.add_argument('--fixture', type=Path)
    action.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
