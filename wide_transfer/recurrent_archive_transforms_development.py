"""Measure early recovery from a freshly tested transformation of an archived controller."""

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
from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer import recurrent_context_transfer_evaluation as transfer
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_randomized_service as service
from wide_transfer import recurrent_randomized_service_development as previous
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_program_factorial import sign_tail
from wide_transfer.verify import ROOT


ARMS = 'fresh_history', 'archive_recheck', 'archive_transform'
PHASES = previous.PHASES
DRAWS = tuple(range(1851220, 1851236))
NAMESPACE = 'disclosed-protected-archive-recovery'
PANELS, LAWS = previous.PANELS, previous.LAWS
TARGETS = (('latent_laminate_curing', 'objective'), ('latent_laminate_curing', 'actions'), ('cable_tension', 'actions'),
           ('latent_archive_restoration', 'objective'), ('latent_archive_restoration', 'actions'),
           ('latent_skill_retention', 'objective'), ('latent_skill_retention', 'actions'))
LOCK = ROOT/'wide_transfer'/'recurrent-archive-transforms-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-archive-transforms.yml',
           'WIDE_TRANSFER_RECURRENT_ARCHIVE_TRANSFORMS.md', 'wide_transfer/recurrent_archive_transforms.py',
           'wide_transfer/recurrent_archive_transforms_development.py', 'wide_transfer/recurrent-randomized-service-verdict.json')


def panel_for(family):
    panel = previous.panel_for(family)
    panel.namespace = NAMESPACE
    return panel


def validate(panel, row, identity):
    with patch.object(previous.checks, 'ARMS', ARMS):
        previous.checks.validate(panel, row, identity)
    initials = []
    for arm, ledger in row['arms'].items():
        attempts = ledger['receipt']['attempts']
        initials.append(attempts[0])
        approved = False
        for attempt in attempts:
            data = attempt['fitted']
            if data.get('archive_candidates'):
                evidence = data['archive_evidence']
                if (not approved or arm == ARMS[0] or data['archive_charge'] > data['fit_charge']
                        or sum(item[4] for item in evidence) != data['archive_charge']
                        or any(not 0 <= item[1] < data['archive_candidates'] for item in evidence)):
                    raise ValueError('each archive comparison needs an earlier certificate and separate metered evidence')
                accepted = [item for item in evidence if item[0] in ('confirm', 'pressure')]
                if data['archive_selected'] and (sum(item[0]=='confirm' for item in accepted) != archive.CHECK_RESETS
                        or any(not item[5] or item[3] < row['baseline']['value'] for item in accepted)):
                    raise ValueError('archive promotion requires independently repeated benign evidence')
            if data.get('archive_changed') and (not data.get('archive_selected') or arm != ARMS[-1]):
                raise ValueError('archive replacement must come from the registered transformation arm')
            if service.is_randomized(attempt['rules']) and not (data.get('history_probes') or data.get('archive_selected')):
                raise ValueError('feedback must come from new randomized probes or a freshly tested archive')
            approved |= attempt['approved']
    if any(initial != initials[0] for initial in initials):
        raise ValueError('all recovery methods must use the same initially available certificate')


def case(identity):
    panel = panel_for(identity[0])
    replay = archive.Replay(lifecycle.short_admission)
    builders = dict(zip(ARMS, (service.build, partial(replay.build, transform=False),
                               partial(replay.build, transform=True)), strict=True))
    with (patch.object(transfer, 'ARMS', ARMS), patch.object(transfer, 'BUILDERS', builders),
          patch.object(transfer, 'control', service.control), patch.object(lifecycle, 'short_admission', replay.remember)):
        row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def outcomes(row):
    for record in previous.outcomes(row):
        arm = record['arm']
        attempts = [entry for entry in row['arms'][arm]['receipt']['attempts'] if entry['finish'] <= record['charged']]
        yield dict(record, **{key: sum(item['fitted'].get(key, 0) for item in attempts) for key in (
            'archive_charge', 'archive_candidates', 'archive_vetoes', 'archive_pressure_veto', 'archive_selected', 'archive_changed')},
            archive_approved=sum(item['approved'] and item['fitted'].get('archive_selected', False) for item in attempts))


def manifest():
    return dict(service=previous.seal(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the archive transformation experiment changed')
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


def read_source(task):
    path, family, law, signature = task
    receipt = read_json(path.with_suffix('.json'))
    if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)):
        raise ValueError(f'the archive source seal changed for {path.name}')
    panel = panel_for(family)
    matched = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for draw, line in zip(DRAWS, stream, strict=True):
            row = json.loads(line)
            validate(panel, row, (family, law, draw))
            matched.extend(outcomes(row))
    return family, law, matched, receipt


def aggregate(source, output):
    signature = seal()
    expected = {f'{family}-{law}.jsonl.gz': (family, law) for family, law in product(PANELS, LAWS)}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected.keys():
        raise ValueError('use every registered raw record archive once')
    gains, cells, receipts, records = {}, {}, [], []
    tasks = [(path, *expected[path.name], signature) for path in paths]
    with ProcessPoolExecutor(max_workers=3) as pool:
        inputs = list(pool.map(read_source, tasks, chunksize=1))
    for family, law, matched, receipt in inputs:
        records.extend(matched)
        for arm, phase in product(ARMS, PHASES):
            cohort = [row for row in matched if row['arm'] == arm and row['phase'] == phase]
            values = [row['gain'] for row in cohort]
            gains[family, law, arm, phase] = values
            known_repairs = [row['repair_delay'] for row in cohort if row['repair_delay'] is not None]
            cells[family, law, arm, phase] = dict(family=family, law=law, arm=arm, phase=phase, draws=len(cohort),
                mean_gain=mean(values), mean_repair_delay=mean(known_repairs) if known_repairs else None,
                **{key: sum(row[key] for row in cohort) for key in ('active', 'changed', 'exposed', 'assessed_harm',
                    'operational_loss', 'paid_loss', 'false_alarm', 'archive_charge', 'archive_candidates', 'archive_vetoes',
                    'archive_pressure_veto', 'archive_selected', 'archive_changed', 'archive_approved')})
        receipts.append(dict(family=family, law=law, **receipt))

    early, final = PHASES[0], PHASES[-1]

    def matched(family, law, phase, comparison):
        return [a-b for a, b in zip(gains[family, law, ARMS[-1], phase], gains[family, law, comparison, phase], strict=True)]

    paired = {}
    for comparison in ARMS[:-1]:
        by_draw = [mean(item) for item in zip(*(matched(family, law, early, comparison) for family, law in TARGETS), strict=True)]
        paired[comparison] = dict(lift=mean(by_draw), p=sign_tail(by_draw))
    primary = [[family, law] for family, law in TARGETS
               if cells[family, law, ARMS[-1], early]['mean_gain'] >= .35
               and mean(matched(family, law, early, ARMS[0])) >= .20
               and mean(matched(family, law, early, ARMS[1])) >= .15]
    preservation = [[family, law, phase] for family, law, phase in product(PANELS, REGIMES, PHASES[1:])
                    if mean(matched(family, law, phase, ARMS[0])) < -.025]
    operational = {arm: sum(cells[family, law, arm, final]['operational_loss'] for family, law in product(PANELS, LAWS))
                   for arm in ARMS}
    paid = sum(cell['paid_loss'] for cell in cells.values() if cell['phase']==final)
    stationary = [family for family in PANELS if cells[family, 'stationary', ARMS[-1], final]['false_alarm']
                  > 1+cells[family, 'stationary', ARMS[0], final]['false_alarm']]
    point_attainment = {phase: {str(target): sum(cells[family, law, ARMS[-1], phase]['mean_gain'] >= target/100
                                              for family, law in product(PANELS, REGIMES))
                                for target in (80, 90)} for phase in PHASES}
    passed = (len(primary) >= 3 and len({family for family, _ in primary}) >= 2 and not (preservation or stationary or paid)
              and operational[ARMS[-1]] <= operational[ARMS[0]]
              and all(effect['lift'] >= .15 and effect['p'] <= .025 for effect in paired.values()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', list(cells.values()))
    write_csv(output/'source-receipts.csv', receipts)
    write_csv(output/'chronology.csv', records)
    write_json(output/'verdict.json', dict(passed=passed, attained=primary, paired=paired, preservation_misses=preservation,
               operational_losses=operational, paid_losses=paid, stationary_misses=stationary, point_attainment=point_attainment))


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
