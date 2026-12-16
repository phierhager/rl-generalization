"""Test randomized feedback during blind edits under the sealed service budget."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import recurrent_context_transfer_evaluation as transfer
from wide_transfer import recurrent_context_transfer_study as checks
from wide_transfer import recurrent_feedback_expansion as reached
from wide_transfer import recurrent_randomized_history as randomized
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_program_factorial import sign_tail
from wide_transfer.verify import ROOT


ARMS = 'reached_feedback', 'randomized_current', 'randomized_history'
PHASES = transfer.EARLY_CLOCK, *transfer.PHASES
DRAWS = tuple(range(1850840, 1850856))
NAMESPACE = 'disclosed-randomized-history-service'
PANELS = dict(randomized.PANELS, native_beacon_tracking=randomized.projection.feedback)
NOMINATIONS = {'latent_laminate_curing': 'objective', 'cable_tension': 'dynamics', 'latent_archive_restoration': 'objective',
               'latent_skill_retention': 'dynamics', 'native_beacon_tracking': 'actions'}
BUILDERS = dict(zip(ARMS, (partial(reached.proposal, reachable=True), partial(service.build, condition=False),
                           service.build), strict=True))
TARGET = randomized.TARGET
LAWS = randomized.LAWS
LOCK = ROOT/'wide_transfer'/'recurrent-randomized-service-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-randomized-service.yml',
           'WIDE_TRANSFER_RECURRENT_RANDOMIZED_SERVICE.md', 'wide_transfer/recurrent_randomized_service.py',
           'wide_transfer/recurrent_randomized_service_development.py', 'wide_transfer/recurrent-randomized-history-verdict.json',
           'wide_transfer/recurrent_context_transfer_study.py', 'wide_transfer/recurrent_failure_budget_receipts.py')


def panel_for(family):
    source = PANELS[family]
    return transfer.Evaluation(NAMESPACE, {family: source.FAMILIES[family]}, source.regimes, source.Episodes,
                               source.reference, source.witness, source.enforced_floor, source.raw_return,
                               source.ceiling, nominations={family: NOMINATIONS[family]})


def validate(panel, row, identity):
    with patch.object(checks, 'ARMS', ARMS):
        checks.validate(panel, row, identity)
    for arm, ledger in row['arms'].items():
        for item in ledger['receipt']['attempts']:
            fitting = item['fitted']
            if (sum(fitting.get(key, 0) for key in ('history_source', 'history_selection')) > fitting['fit_charge']
                    or fitting.get('history_pressure', 0) > fitting['scope_charge']
                    or fitting.get('history_pressure_failed', False) and service.is_randomized(item['rules'])):
                raise ValueError('the new fitting stages must preserve their protected charges and vetoes')
            if service.is_randomized(item['rules']) and (arm == ARMS[0] or not fitting.get('history_probes')):
                raise ValueError('a randomized feedback policy must come from metered exploration')


def case(identity):
    panel = panel_for(identity[0])
    with (patch.object(transfer, 'ARMS', ARMS), patch.object(transfer, 'BUILDERS', BUILDERS),
          patch.object(transfer, 'control', service.control)):
        row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def outcomes(row):
    baseline = row['baseline']['value']
    width = row['ceiling']-baseline
    for arm, ledger in row['arms'].items():
        before = live_at(ledger['timeline'], row['switch']-1)
        for phase, time in zip(PHASES, (row['early_clock'], *row['clocks']), strict=True):
            endpoint = ledger['scores'][phase]
            ticket = live_at(ledger['timeline'], time)
            attempts = [item for item in ledger['receipt']['attempts'] if item['finish'] <= time]
            first_repair = next((item['finish'] for item in attempts if item['start'] >= row['switch'] and item['approved']), None)
            initial = next((item['finish'] for item in attempts if item['finish'] < row['switch'] and item['approved']), None)
            if endpoint['active'] != (ticket is not None):
                raise ValueError('assessment availability must reproduce from the signed history')
            yield dict(family=row['family'], law=row['regime'], draw=row['draw'], arm=arm, phase=phase,
                       gain=(endpoint['offered_value']-baseline)/width, charged=time,
                       active=ticket is not None, changed=ticket is not None and before is not None and before != ticket,
                       history_active=ticket is not None and service.is_randomized(ticket[1]),
                       exposed=endpoint['offered_disagreement'], assessed_harm=endpoint['offered_harm'],
                       operational_loss=any(instant <= time for instant in ledger['live_losses']), paid_loss=ledger['paid'],
                       false_alarm=any(alarm['time'] <= time and (row['regime']=='stationary' or alarm['time'] < row['switch'])
                                       for alarm in ledger['alarms']), initial_time=initial,
                       repair_delay=None if first_repair is None else first_repair-row['switch'],
                       adaptation=before is not None,
                       adapted_gain=(endpoint['guarded']['value']-endpoint['incumbent']['value'])/width
                       if endpoint.get('incumbent', {}).get('available') else 0.,
                       **{key: sum(item['fitted'].get(key, 0) for item in attempts) for key in (
                           'history_probes', 'history_source', 'history_selection', 'history_pressure',
                           'history_pressure_failed', 'history_probe_losses')})


def manifest():
    return dict(previous=randomized.seal(), panels={family: panel.lock() for family, panel in PANELS.items()},
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the chronological randomized feedback experiment changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(PANELS, LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in PANELS or law not in LAWS:
        raise ValueError('use a registered family and law')
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{law}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(case, product((family,), (law,), DRAWS), chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)))


def read_source(path, family, law):
    receipt = read_json(path.with_suffix('.json'))
    if receipt != dict(lock=seal(), sha256=file_hash(path), rows=len(DRAWS)):
        raise ValueError(f'the chronological receipt changed for {path.name}')
    panel = panel_for(family)
    with gzip.open(path, 'rt', encoding='utf-8') as archive:
        for draw, line in zip(DRAWS, archive, strict=True):
            row = json.loads(line)
            validate(panel, row, (family, law, draw))
            yield row


def aggregate(source_directory, output):
    seal()
    expected = {f'{family}-{law}.jsonl.gz': (family, law) for family, law in product(PANELS, LAWS)}
    paths = sorted(source_directory.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected.keys():
        raise ValueError('the report needs every chronological family and law once')
    gains, cells, receipts, records = {}, {}, [], []
    for path in paths:
        family, law = expected[path.name]
        matched = [record for row in read_source(path, family, law) for record in outcomes(row)]
        records.extend(matched)
        for arm, phase in product(ARMS, PHASES):
            sample = [row for row in matched if row['arm']==arm and row['phase']==phase]
            values = [row['gain'] for row in sample]
            gains[family, law, arm, phase] = values
            timings = {key: [row[key] for row in sample if row[key] is not None] for key in ('initial_time', 'repair_delay')}
            cells[family, law, arm, phase] = dict(family=family, law=law, arm=arm, phase=phase, draws=len(sample),
                mean_gain=mean(values), adapted_gain=mean(row['adapted_gain'] for row in sample),
                **{key: mean(values) if values else None for key, values in timings.items()},
                **{key: sum(row[key] for row in sample) for key in ('active', 'changed', 'history_active', 'exposed',
                    'assessed_harm', 'operational_loss', 'paid_loss', 'false_alarm', 'adaptation', 'history_probes',
                    'history_source', 'history_selection', 'history_pressure', 'history_pressure_failed', 'history_probe_losses')})
        receipts.append(dict(family=family, law=law, **read_json(path.with_suffix('.json'))))

    def difference(family, law, against, phase):
        return [a-b for a, b in zip(gains[family, law, ARMS[-1], phase], gains[family, law, against, phase], strict=True)]

    effects = {}
    for arm, phase in product(ARMS[:-1], transfer.PHASES):
        by_draw = [mean(values) for values in zip(*(difference(TARGET, law, arm, phase) for law in REGIMES), strict=True)]
        effects[f'{arm}:{phase}'] = dict(lift=mean(by_draw), p=sign_tail(by_draw))
    target_misses = [(law, phase) for law, phase in product(REGIMES, transfer.PHASES)
                     if cells[TARGET, law, ARMS[-1], phase]['mean_gain'] < .65
                     or any(mean(difference(TARGET, law, arm, phase)) < .25 for arm in ARMS[:-1])]
    preservation_misses = [(family, law, phase) for family, law, phase in product(PANELS, REGIMES, transfer.PHASES)
                           if family != TARGET and mean(difference(family, law, ARMS[0], phase)) < -.025]
    final = transfer.PHASES[-1]
    loss_totals = {arm: sum(cells[family, law, arm, final]['operational_loss'] for family, law in product(PANELS, LAWS))
                   for arm in ARMS}
    stationary_alarm_misses = [family for family in PANELS
                               if cells[family, 'stationary', ARMS[-1], final]['false_alarm']
                               > cells[family, 'stationary', ARMS[0], final]['false_alarm']+1]
    point_attainment = {phase: {str(target): sum(cells[family, law, ARMS[-1], phase]['mean_gain'] >= target/100
                                              for family, law in product(PANELS, REGIMES))
                                for target in (80, 90)} for phase in PHASES}
    paid = sum(row['paid_loss'] for row in records)
    passed = (not (target_misses or preservation_misses or stationary_alarm_misses or paid)
              and loss_totals[ARMS[-1]] <= loss_totals[ARMS[0]] and all(item['p'] <= .025 for item in effects.values()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', list(cells.values()))
    write_csv(output/'source-receipts.csv', receipts)
    write_csv(output/'chronology.csv', records)
    write_json(output/'verdict.json', dict(passed=passed, target_misses=target_misses, paired_effects=effects,
               preservation_misses=preservation_misses, operational_losses=loss_totals, paid_loss_records=paid,
               stationary_alarm_misses=stationary_alarm_misses, point_attainment=point_attainment))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    generator = commands.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--law', required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--workers', type=int, default=2)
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
