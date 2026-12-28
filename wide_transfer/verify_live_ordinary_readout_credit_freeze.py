"""Reproduce the ordinary-readout learner and scorer before selecting fresh tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_ordinary_readout_credit_runner as runner
from wide_transfer import live_recipe_excitation_external as disclosed
from wide_transfer.verify import ROOT


BASE = 'live-ordinary-readout-credit'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
HISTORIES = ROOT / f'wide_transfer/{BASE}-engineering.csv'
CELLS = ROOT / f'wide_transfer/{BASE}-engineering-cells.csv'
VERDICT = ROOT / f'wide_transfer/{BASE}-engineering-verdict.json'
PREVIOUS = ROOT / 'wide_transfer/live-recipe-excitation-external-verification.json'
DEVELOPMENT = ROOT / 'wide_transfer/live-ordinary-readout-credit-development.csv'
SOURCES = ('WIDE_TRANSFER_LIVE_ORDINARY_READOUT_CREDIT_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           *(f'wide_transfer/{name}.py' for name in (
               'verify_live_ordinary_readout_credit_freeze', 'live_ordinary_readout_credit_runner',
               'live_ordinary_readout_credit_development', 'ordinary_readout_credit_development',
               'causal_readout_return_development', 'command_readout_evidence_development',
               'live_additive_recipe_engineering', 'live_recipe_probe_excitation_development',
               'live_event_order_development', 'live_frame_memory_development', 'live_action_memory_development',
               'observation_payoff_binding_live_development', 'history_return_live_development',
               'history_return_contrast_development', 'evidence_selected_control', 'envelope_learner',
               'observed_dynamics_service', 'sequential_readout_entry', 'matched_pressure_witness_boundary',
               'live_recipe_excitation_runner', 'live_additive_recipe_runner', 'live_action_memory_runner',
               'live_frame_memory_runner', 'live_report_group_runner', 'recipe_probe_excitation_development')),
           *(path.relative_to(ROOT).as_posix() for path in (HISTORIES, CELLS, VERDICT, PREVIOUS, DEVELOPMENT)))


def cases():
    scored = [(disclosed.__name__, (family, law, runner.ENGINEERING), True)
              for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    from wide_transfer.live_ordinary_readout_credit_development import engineering
    supplemental = [(name, identity, False) for name, identity in engineering(smoke=True)
                    if name != disclosed.__name__]
    return tuple(scored + supplemental)


def manifest():
    prior = read_json(PREVIOUS)
    if (prior['registration'] != disclosed.lock() or prior['shards'] != len(disclosed.matrix())
            or prior['byte_exact'] != prior['histories'] or prior['matched_draws'] != 30_720):
        raise ValueError('require the complete independently verified targeted scout report')
    return dict(primary=runner.PRIMARY, previous=prior['registration'], previous_report=prior['report'],
                engineering=runner.ENGINEERING, draws=list(runner.DRAWS),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen ordinary-readout learner or scorer changed')
    return file_hash(LOCK)


def measure(case):
    name, identity, score = case
    design = import_module(name)
    row = runner.learner.paired(design, identity, runner.NAMESPACE)
    histories = runner.learner.service.trace_receipts(row)
    cells = [runner.cell(design, (row,), arm) for arm in runner.ARMS] if score else []
    return histories, cells


def build(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, measurements in pool.map(measure, cases()):
            histories.extend(records)
            cells.extend(measurements)
    fixtures = tuple(output / path.name for path in (HISTORIES, CELLS, VERDICT))
    write_csv(fixtures[0], histories)
    write_csv(fixtures[1], cells)
    write_json(fixtures[2], runner.verdict(disclosed, cells))
    return fixtures


def hosted(output, workers):
    seal = lock()
    reproduced = build(output, workers)
    hashes = tuple(map(file_hash, reproduced))
    if hashes != tuple(map(file_hash, (HISTORIES, CELLS, VERDICT))):
        raise ValueError('the hosted learner and scorer did not reproduce the sealed fixtures')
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
