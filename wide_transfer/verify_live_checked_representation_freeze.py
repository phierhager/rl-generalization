"""Reproduce the checked-representation learner and scorer before task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_checked_representation_runner as runner
from wide_transfer import live_numeric_archive_screen_external as prior
from wide_transfer import live_numeric_transition_pressure_external as disclosed
from wide_transfer import verify_live_numeric_archive_screen_freeze as prior_learner
from wide_transfer.live_additive_recipe_engineering import trace_receipts
from wide_transfer.verify import ROOT


BASE = 'live-checked-representation'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PREVIOUS = ROOT / f'wide_transfer/{prior.BASE}-verification.json'
DEVELOPMENT = ROOT / f'wide_transfer/{BASE}-portfolio-development.csv'
SOURCES = (
    'WIDE_TRANSFER_LIVE_CHECKED_REPRESENTATION_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    *(f'wide_transfer/{name}.py' for name in (
        'verify_live_checked_representation_freeze', 'live_checked_representation_runner',
        'live_checked_representation_portfolio_development', 'live_promoted_command_field_development',
        'promoted_command_field_development', 'live_block_exploration_development',
        'live_irreversible_public_block_development', 'irreversible_public_block_development',
        'irreversible_program_bank_development', 'irreversible_directional_bank_development',
        'archived_public_program_development')),
    *prior_learner.SOURCES,
    *prior.SOURCES,
    *(path.relative_to(ROOT).as_posix() for path in (*FIXTURES, PREVIOUS, DEVELOPMENT)),
)


def cases():
    ordinary = tuple((disclosed.__name__, family, law, law, True)
                     for family in disclosed.FAMILIES for law in disclosed.regimes(family))
    numeric = runner.learner.numeric
    readouts = numeric.coordinates.prior.FAMILIES
    values = tuple((readouts[family].__name__, family, 'observation', 'move_digit_then_affine', False)
                   for family in numeric.coordinates.STRIDES)
    blocks = runner.learner.stages.blocks.earlier
    programs = tuple((blocks.additional.__name__, family, 'observation', 'observation', False)
                     for family in (blocks.DICTIONARY, blocks.OH_HELL))
    return ordinary + values + programs


def manifest():
    earlier = read_json(PREVIOUS)
    if (earlier['registration'] != prior.lock() or earlier['shards'] != len(prior.matrix())
            or earlier['histories'] != earlier['byte_exact']
            or earlier['matched_draws'] != len(prior.study.DRAWS) * 30):
        raise ValueError('require the complete authenticated equal-slot archive comparison')
    return dict(primary=runner.PRIMARY, previous=earlier['registration'], previous_report=earlier['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked-representation learner or scorer changed')
    return file_hash(LOCK)


def measure(case):
    module, family, law, fixture, registered_scorer = case
    panel = import_module(module)
    with runner.learner.numeric.disclosed_readout_edit(panel, family, fixture):
        trace = runner.evaluate_case(module, (family, law, runner.ENGINEERING))
    records = []
    for record in trace_receipts(trace):
        events = trace['arms'][record['arm']].get('binding_events', ())
        counts = {f'{route}_fits': sum(bool(event.get(fitted)) for event in events)
                  for route, (fitted, _) in runner.ROUTES.items()}
        records.append(dict(record, fixture=fixture, **counts))
    return records, [runner.cell(panel, (trace,), arm) for arm in runner.ARMS] if registered_scorer else []


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, statistics in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(statistics)
    if not all(any(row['arm'] == runner.PRIMARY and row[f'{route}_fits'] for row in histories)
               for route in runner.ROUTES):
        raise ValueError('the disclosed reproduction must exercise both representation routes')
    destinations = tuple(output / path.name for path in FIXTURES)
    write_csv(destinations[0], histories)
    write_csv(destinations[1], cells)
    write_json(destinations[2], runner.verdict(disclosed, cells))
    return destinations


def hosted(output, workers):
    seal = lock()
    hashes = tuple(map(file_hash, build(output, workers)))
    if hashes != tuple(map(file_hash, FIXTURES)):
        raise ValueError('hosted learner and scorer differ from the sealed representation fixtures')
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
