"""Assemble a locked comparison of learned report-group proposals."""

import argparse
from collections import defaultdict
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observed_report_structure_development as study
from wide_transfer import verify_observation_live_credit_transfer as frozen
from wide_transfer.verify import ROOT


BASE = 'observed-report-structure-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
TARGETS = ('irreversible_censored_parcel_sorting', 'observation'), ('stochastic_interleaved_record_linkage', 'observation')
SOURCES = ('WIDE_TRANSFER_OBSERVED_REPORT_STRUCTURE_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', ENGINEERING.relative_to(ROOT).as_posix(),
           'wide_transfer/observed_report_structure.py', 'wide_transfer/observed_report_structure_development.py',
           'wide_transfer/observed_report_structure_report.py',
           'wide_transfer/verify_observed_report_structure_report.py',
           'wide_transfer/observation-live-credit-transfer-external-verification.json',
           'wide_transfer/offline-resonance-assignment-opportunity.csv')


def manifest():
    return dict(namespace=study.NAMESPACE, engineering=study.ENGINEERING, draws=list(study.DRAWS),
                preceding_learner=frozen.lock(), preceding_live_panel=study.external.lock(),
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the report group development registration changed')
    return file_hash(LOCK)


def check_selection(row, floor):
    measured = json.loads(row['measurements'])
    ordered = [label for label in measured if label.startswith('group_')]
    if (len(measured) != int(row['candidates']) or 'fresh' not in measured
            or any(not 0. <= value <= 1. for value in measured.values()) or int(row['screen_charge']) <= 0):
        raise ValueError('a protected screen needs bounded return evidence')
    margin = study.live.credit.ADVANTAGE * (1. - floor)
    pick = 'credit' if measured.get('credit', floor) - measured['fresh'] >= margin else 'fresh'
    group = max(ordered, key=measured.__getitem__) if ordered else None
    if group and measured[group] - measured[pick] >= margin:
        pick = group
    if row['selected'] != pick or row['accepted'] != str(measured[pick] >= floor + study.live.binding.SCREEN_GAIN*(1-floor)):
        raise ValueError('select and abstain according to the preregistered six-trial comparison')
    if row['group_diagnostic'] != (group or ''):
        raise ValueError('always evaluate the best observed group proposal for attribution')
    if row['accepted'] == 'False' and float(row['gain']) != 0.:
        raise ValueError('a declined proposal must take the reference during assessment')


def load(draw, path):
    tasks = {(family, law): import_module(name).FAMILIES[family] for name, (family, law, _) in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if int(row['draw']) != draw or key not in tasks or arm not in study.ARMS or arm in records[key]:
            raise ValueError('require the original law, draw and arm roster')
        records[key][arm] = row
    for key, spec in tasks.items():
        group = records[key]
        if group.keys() != set(study.ARMS) or any(row['refused'] != str(not spec.qualified) for row in group.values()):
            raise ValueError('all arms must record the same protected capability determination')
        if spec.qualified:
            shared = ('fit_sha256', 'fit_charge', 'fit_resets', 'above_reference_fit', 'groups', 'period', 'report_partition')
            if any(len({row[field] for row in group.values()}) != 1 for field in shared):
                raise ValueError('all arms must use identical protected fitting histories')
            for row in group.values():
                if (not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12
                        or int(row['fit_resets']) != study.FIT or int(row['assessment_charge']) <= 0):
                    raise ValueError('assess every candidate under the fixed bounded comparison')
                check_selection(row, spec.baseline)
            if not int(group[study.GROUPED]['groups']):
                weighted = group[study.WEIGHTED]
                if any(group[study.GROUPED][field] != weighted[field] for field in
                       ('selected', 'accepted', 'measurements', 'gain', 'assessment_sha256')):
                    raise ValueError('the screened incumbent is the fallback for unresolved groups')
        elif any(row['gain'] or any(int(row[field]) for field in ('fit_charge', 'screen_charge', 'assessment_charge'))
                 for row in group.values()):
            raise ValueError('refusal must leave zero spend and no measured action gain')
        yield key, group


def cell(key, group):
    def lift(other):
        return mean(float(draw[study.GROUPED]['gain']) - float(draw[other]['gain']) for draw in group)

    primary = [draw[study.GROUPED] for draw in group]
    nominated = [float(row['group_diagnostic_gain']) for row in primary if row['group_diagnostic_gain']]
    partition_matches = None
    if key == study.RESONANCE_DIAGNOSTIC:
        process = study.external.TASKS[key[0]]
        truth = {frozenset(process.permutation[1+3*role+tone] for tone in range(3)) for role in range(3)}
        partition_matches = sum({frozenset(words) for words in json.loads(row['report_partition'] or '[]')} == truth
                                and int(row['period'] or 0) == process.period for row in primary)
    return dict(family=key[0], law=key[1], draws=len(group), structured=sum(int(row['groups']) > 0 for row in primary),
                exact_resonance_partition=partition_matches,
                grouped_deployments=sum(row['accepted'] == 'True' and row['selected'].startswith('group_') for row in primary),
                group_assessments=len(nominated), diagnostic_group_gain=mean(nominated) if nominated else None,
                mean_positive_fit=mean(int(row['above_reference_fit']) for row in primary),
                primary_lift_vs_fresh=lift(study.CONTROL), primary_lift_vs_weighted=lift(study.WEIGHTED),
                matched_cost=all(all(len({row[field] for row in draw.values()}) == 1
                                     for field in ('fit_charge', 'screen_charge', 'assessment_charge')) for draw in group),
                raw_losses=sum(int(row[field]) for draw in group for row in draw.values()
                               for field in ('fit_raw_losses', 'screen_raw_losses', 'raw_losses'))
                + sum(int(row['group_diagnostic_losses']) for row in primary if int(row['group_diagnostic_charge'] or 0)),
                **{f'gain_{arm}': mean(float(draw[arm]['gain']) for draw in group) for arm in study.ARMS})


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every original scientific and engineering draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('the hosted engineering result must reproduce the frozen fixture')
    matched = defaultdict(list)
    for draw in draws:
        for condition, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[condition].append(group)
    if any(len(group) != len(study.DRAWS) for group in matched.values()):
        raise ValueError('each condition must include all matched fresh draws')
    refusals = [key for key, group in matched.items() if group[0][study.CONTROL]['refused'] == 'True']
    cells = {key: cell(key, group) for key, group in matched.items() if key not in refusals}

    def lift_bound(summary):
        return min(summary['primary_lift_vs_fresh'], summary['primary_lift_vs_weighted'])

    gates = dict(target_gain=all(lift_bound(cells[key]) >= .05 for key in TARGETS),
                 target_frontier=all(cells[key][f'gain_{study.GROUPED}'] >= .80 for key in TARGETS),
                 grouping=all(cells[key]['structured'] >= .80 * len(study.DRAWS) for key in TARGETS),
                 preservation=all(lift_bound(summary) >= -.05 for key, summary in cells.items() if key not in TARGETS),
                 matched_cost=all(summary['matched_cost'] for summary in cells.values()),
                 scope=all(summary['raw_losses'] == 0 for summary in cells.values()), refusal=len(refusals) == 4)
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, records=len(rows),
                   refused=sum(row['refused'] == 'True' for row in rows),
                   targets={key[0]: cells[key] for key in TARGETS}, resonance=cells[study.RESONANCE_DIAGNOSTIC],
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', rows)
    write_csv(output/'cells.csv', [summary for _, summary in sorted(cells.items())])
    write_json(output/'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_mutually_exclusive_group()
    commands.add_argument('--check-lock', action='store_true')
    commands.add_argument('--seal', action='store_true')
    cli.add_argument('--source', type=Path)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    elif args.check_lock:
        print(lock())
    elif args.source is None or args.output is None:
        cli.error('provide the source archives and report destination')
    else:
        assemble(args.source, args.output)
