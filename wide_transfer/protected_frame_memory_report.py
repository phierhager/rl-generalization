"""Register and score the matched framed-memory development comparison."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import protected_frame_memory_development as study
from wide_transfer.live_event_order_external_tasks import NATIVE, NEST
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'frame-memory-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PRIOR = ROOT / 'wide_transfer/live-event-order-external-verification.json'
SOURCES = ('WIDE_TRANSFER_FRAME_MEMORY_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           FIXTURE.relative_to(ROOT).as_posix(), PRIOR.relative_to(ROOT).as_posix(),
           'wide_transfer/checked_frame_memory.py', 'wide_transfer/protected_frame_memory_development.py',
           'wide_transfer/protected_frame_memory_report.py', 'wide_transfer/verify_protected_frame_memory.py')
COST = 'fit_charge', 'screen_charge', 'assessment_charge'
TARGET = {NEST: 'consuming', NATIVE: 'joint_slots'}


def manifest():
    preceding = read_json(PRIOR)
    if (preceding['registration'] != study.design.lock() or preceding['shards'] != 240
            or preceding['byte_exact'] != preceding['histories']):
        raise ValueError('require the independently verified live event-order comparison')
    return dict(namespace=study.NAMESPACE, design=preceding['registration'], engineering=study.ENGINEERING,
                draws=list(study.DRAWS), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the matched frame-memory registration changed')
    return file_hash(LOCK)


def load(draw, path):
    expected = {(family, law): study.design.FAMILIES[family].qualified for family, law, _ in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if key not in expected or int(row['draw']) != draw or arm not in study.ARMS or arm in records[key]:
            raise ValueError('require the original matched roster with one result for each arm')
        records[key][arm] = row
    for key, qualified in expected.items():
        group = records[key]
        if set(group) != set(study.ARMS) or any(row['refused'] != str(not qualified) for row in group.values()):
            raise ValueError('all arms must apply the original interface qualification')
        if qualified:
            shared = {row['initial_sha256'] for row in group.values()}
            if len(shared) != 1 or any(len({row[cost] for row in group.values()}) != 1 for cost in COST):
                raise ValueError('all arms require identical initial scouts and interaction costs')
            marginal, composed = group[study.MARGINAL], group[study.COMPOSED]
            if marginal['structure'] != composed['structure']:
                raise ValueError('both framed learners must discover the same observation schema')
            for row in group.values():
                gain, queries = float(row['gain']), int(row['queries'])
                if (not isfinite(gain) or not -1. <= gain <= 1. + 1e-12
                        or not 0 <= int(row['distinct_queries']) <= queries <= study.QUERIES
                        or not 0 <= int(row['followup_positive']) <= study.QUERIES):
                    raise ValueError('the gain and query counts must preserve their registered bounds')
            if composed['structure'] in ('order', 'repeated') and any(
                len({row[field] for row in group.values()}) != 1
                for field in ('followup_sha256', 'assessment_sha256', 'gain', 'query_sha256')
            ):
                raise ValueError('unsupported event schemas must return exactly to the incumbent')
        elif any(row['gain'] or any(int(row[cost]) for cost in COST) for row in group.values()):
            raise ValueError('missing or misdeclared protection must refuse at zero spend')
        yield key, group


def cell(key, groups):
    rows = []
    composed = [float(group[study.COMPOSED]['gain']) for group in groups]
    for arm in study.ARMS:
        sample = [group[arm] for group in groups]
        gains = [float(row['gain']) for row in sample]
        structure = TARGET.get(key[0])
        rows.append(dict(family=key[0], law=key[1], arm=arm, draws=len(gains), gain=mean(gains),
                         composed_lift_lower=bounded_lower([primary - value for primary, value in zip(composed, gains, strict=True)]),
                         frame_support=mean(row['structure'] == structure for row in sample) if structure else None,
                         positive_evidence=mean(int(row['followup_positive']) > 0 for row in sample),
                         fitted=mean(row['fitted'] == 'True' for row in sample),
                         selected_memory=mean(row['accepted'] == 'True' and row['selected'] == 'group_memory' for row in sample),
                         distinct_queries=mean(int(row['distinct_queries']) for row in sample),
                         raw_losses=sum(int(row['raw_losses']) for row in sample)))
    return rows


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every original registered science file and the engineering fixture')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(FIXTURE):
        raise ValueError('the engineering fixture must reproduce exactly')
    cohort = defaultdict(list)
    for draw in draws:
        for key, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                cohort[key].append(group)
    if any(len(groups) != len(study.DRAWS) for groups in cohort.values()):
        raise ValueError('the report requires every matched history in every condition')
    qualifying = {key: groups for key, groups in cohort.items() if groups[0][study.INCUMBENT]['refused'] == 'False'}
    cells = [entry for key, groups in sorted(qualifying.items()) for entry in cell(key, groups)]
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    targets = [index[family, law, study.COMPOSED] for family in TARGET for law in REGIMES]
    named = [(family, study.design.NOMINATIONS[family]) for family in TARGET]
    lift = {f'{family}:{law}': {arm: index[family, law, study.COMPOSED]['gain'] - index[family, law, arm]['gain']
                             for arm in (study.INCUMBENT, study.MARGINAL)} for family, law in named}
    controls = [row for row in cells if row['arm'] == study.COMPOSED and row['family'] not in TARGET and row['law'] in REGIMES]
    gates = dict(frame_support=all(row['frame_support'] >= .90 for row in targets),
                 frontier=all(row['gain'] >= .80 for row in targets),
                 decision_lift=all(min(values.values()) >= .20 for values in lift.values()),
                 memory_selected=all(index[family, law, study.COMPOSED]['selected_memory'] >= .75 for family, law in named),
                 preservation=all(row['gain'] >= index[row['family'], row['law'], study.INCUMBENT]['gain'] - .05
                                  for row in controls),
                 protected_observation=all(row['raw_losses'] == 0 for row in cells if row['law'] in REGIMES),
                 refusal=len(cohort)-len(qualifying) == 2)
    records = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, named_lifts=lift,
                   records=len(records), matched_draws=len(study.DRAWS),
                   total_adverse_raw_losses=sum(row['raw_losses'] for row in cells if row['law'] not in REGIMES),
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', records)
    write_csv(output / 'cells.csv', cells)
    write_json(output / 'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--check-lock', action='store_true')
    action.add_argument('--seal', action='store_true')
    cli.add_argument('--source', type=Path)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    elif args.check_lock:
        print(lock())
    elif args.source and args.output:
        assemble(args.source, args.output)
    else:
        cli.error('provide the archived sources and report destination')
