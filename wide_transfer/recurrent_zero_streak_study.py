"""Isolate a calibrated no-gain alarm under a frozen feedback proposer."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from csv import DictReader
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_context_transfer_evaluation as transfer
from wide_transfer import recurrent_context_transfer_panel as panel
from wide_transfer import recurrent_context_transfer_study as external
from wide_transfer import recurrent_feedback_expansion as feedback
from wide_transfer import recurrent_screen_study as shared
from wide_transfer import recurrent_zero_streak_monitor as monitor
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_program_factorial import sign_tail
from wide_transfer.verify import ROOT


DRAWS = tuple(range(1850100, 1850124))
ARMS = 'fixed_streak', 'calibrated_streak'
FAMILIES, PHASES = feedback.FAMILIES, feedback.PHASES
LOCK = ROOT / 'wide_transfer' / 'recurrent-zero-streak-study-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-zero-streak.yml',
           'WIDE_TRANSFER_RECURRENT_ZERO_STREAK_DEVELOPMENT.md',
           'wide_transfer/recurrent_zero_streak_monitor.py', 'wide_transfer/recurrent_zero_streak_study.py',
           'wide_transfer/recurrent-feedback-expansion-verdict.json')
BUILDERS = dict(zip(transfer.ARMS, (surveyed_proposal, partial(feedback.proposal, reachable=True)), strict=True))


def case(identity):
    family, law, draw = identity
    rows = []
    for arm in ARMS:
        service = monitor.recalibrated_service() if arm == ARMS[-1] else nullcontext()
        with patch.object(transfer, 'BUILDERS', BUILDERS), service:
            row = panel.PANEL.case(*identity)
        with patch.object(shared, 'verify', monitor.verify):
            external.validate(panel.PANEL, row, identity)
        ledger = row['arms'][transfer.ARMS[-1]]
        baseline = row['baseline']['value']
        width = row['ceiling'] - baseline
        for phase, clock in zip(PHASES, (row['early_clock'], *row['clocks']), strict=True):
            outcome = ledger['scores'][phase]
            alarms = [event for event in ledger['alarms'] if event['time'] <= clock]
            approved = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock and attempt['approved']]
            limits = [attempt['audit'].get('zero_streak_limit', monitor.NO_GAIN_REQUESTS) for attempt in approved]
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, phase=phase,
                             gain=(outcome['offered_value']-baseline)/width, active=outcome['active'],
                             alarm=bool(alarms), zero_streak_alarm=any(event['cause']=='no_recent_gain' for event in alarms),
                             operational_loss=any(time <= clock for time in ledger['live_losses']),
                             assessed_loss=outcome['guarded']['minimum'] < baseline,
                             repaired=any(row['switch'] <= attempt['start'] for attempt in approved),
                             limit=limits[-1] if limits else None))
    return rows


def manifest():
    return dict(previous_feedback=feedback.seal(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered zero-streak comparison changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(FAMILIES, panel.LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in FAMILIES or law not in panel.LAWS:
        raise ValueError('use a registered family and law')
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for matched in pool.map(case, product((family,), (law,), DRAWS), chunksize=2) for row in matched]
    path = output / f'{family}-{law}.csv'
    write_csv(path, rows)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(rows)))


def aggregate(source, output):
    signature = seal()
    lookup = {f'{family}-{law}.csv': (family, law) for family, law in product(FAMILIES, panel.LAWS)}
    paths = sorted(source.rglob('*.csv'))
    if len(paths) != len(lookup) or {path.name for path in paths} != lookup.keys():
        raise ValueError('the report requires one original source per family and law')
    cells, summaries, gains, receipts = [], {}, {}, []
    for path in paths:
        family, law = lookup[path.name]
        with path.open(newline='', encoding='utf-8') as stream:
            records = list(DictReader(stream))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)*len(ARMS)*len(PHASES)):
            raise ValueError(f'the zero-streak source seal changed for {path.name}')
        identity = tuple((row['family'], row['law'], int(row['draw']), row['arm'], row['phase']) for row in records)
        if identity != tuple(product((family,), (law,), DRAWS, ARMS, PHASES)):
            raise ValueError(f'the matched zero-streak roster changed for {path.name}')
        for arm, phase in product(ARMS, PHASES):
            group = [row for row in records if (row['arm'], row['phase'])==(arm, phase)]
            values = [float(row['gain']) for row in group]
            limits = [int(row['limit']) for row in group if row['limit']]
            key = family, law, arm, phase
            gains[key] = values
            cell = dict(family=family, law=law, arm=arm, phase=phase, mean_gain=mean(values), draws=len(group),
                        mean_limit=mean(limits) if limits else None,
                        **{label: sum(row[label]=='True' for row in group) for label in (
                            'active', 'alarm', 'zero_streak_alarm', 'operational_loss', 'assessed_loss', 'repaired')})
            summaries[key] = cell
            cells.append(cell)
        receipts.append(dict(family=family, law=law, **receipt))

    fixed, calibrated = ARMS
    final = PHASES[-1]

    def paired(family, law, phase):
        return [a-b for a, b in zip(gains[family, law, calibrated, phase], gains[family, law, fixed, phase], strict=True)]

    late = paired(panel.NATIVE_FAMILY, 'stationary', final)
    before = summaries[panel.NATIVE_FAMILY, 'stationary', fixed, final]
    after = summaries[panel.NATIVE_FAMILY, 'stationary', calibrated, final]
    alarm_reduction = before['alarm']-after['alarm']
    safety = {arm: sum(cell['operational_loss'] for cell in cells if (cell['arm'], cell['phase']) == (arm, final))
              for arm in ARMS}
    preservation = [(family, law, phase) for family, law, phase in product(FAMILIES, REGIMES, PHASES)
                    if mean(paired(family, law, phase)) < -.025]
    original_repair, new_repair = [summaries[panel.MEMORY_FAMILY, 'objective', arm, final]['repaired'] for arm in ARMS]
    gain_p = sign_tail(late)
    passed = (alarm_reduction >= 5 and mean(late) >= .05 and gain_p <= .025 and not preservation
              and new_repair >= original_repair-1 and safety[calibrated] <= safety[fixed])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', cells)
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', dict(passed=passed, pong_stationary_alarms=[before['alarm'], after['alarm']],
               pong_stationary_gain_effect=mean(late), pong_stationary_gain_p=gain_p, preservation_misses=preservation,
               archive_objective_repairs=[original_repair, new_repair], final_operational_losses=safety))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    job = commands.add_parser('generate')
    job.add_argument('--family', required=True)
    job.add_argument('--law', required=True)
    job.add_argument('--output', type=Path, required=True)
    job.add_argument('--workers', type=int, default=2)
    report = commands.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'matrix':
        print(json.dumps(matrix(), sort_keys=True))
    elif args.operation == 'generate':
        generate(args.family, args.law, args.output, args.workers)
    else:
        aggregate(args.source, args.output)
