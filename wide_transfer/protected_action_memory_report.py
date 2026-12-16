"""Register and evaluate protected acquisition of action-dependent frame memory."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import checked_action_memory as memory
from wide_transfer import protected_action_memory_development as study
from wide_transfer.live_frame_memory_external_tasks import SYNDROME
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.protected_frame_memory_report import COST
from wide_transfer.verify import ROOT


BASE = 'action-memory-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PRIOR = ROOT / 'wide_transfer/live-frame-memory-external-verification.json'
NOMINATED = study.disclosed.NOMINATIONS[SYNDROME]
SOURCES = ('WIDE_TRANSFER_ACTION_MEMORY_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/checked_action_memory.py', 'wide_transfer/protected_action_memory_development.py',
           'wide_transfer/protected_action_memory_report.py', 'wide_transfer/verify_protected_action_memory.py',
           'wide_transfer/protected_frame_memory_development.py', 'wide_transfer/checked_frame_memory.py',
           'wide_transfer/verify_observation_latent_excitation_report.py',
           FIXTURE.relative_to(ROOT).as_posix(), PRIOR.relative_to(ROOT).as_posix())


def manifest():
    prior = read_json(PRIOR)
    if (prior['registration'] != study.disclosed.lock() or prior['shards'] != 240
            or prior['byte_exact'] != prior['histories']):
        raise ValueError('the development roster requires the independently verified frame-memory holdout')
    return dict(namespace=study.NAMESPACE, preceding_panel=prior['registration'], controls=study.earlier.lock(),
                engineering=study.ENGINEERING, draws=list(study.DRAWS), sources={path: file_hash(ROOT/path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected action-memory registration changed')
    return file_hash(LOCK)


def read_draw(path, draw):
    expected = {(family, law): study.panel(family).FAMILIES[family].qualified for family, law, _ in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if key not in expected or int(row['draw']) != draw or arm not in study.ARMS or arm in records[key]:
            raise ValueError('require a unique matched result per registered condition and arm')
        records[key][arm] = row
    for key, qualified in expected.items():
        group = records[key]
        if set(group) != set(study.ARMS) or any(row['refused'] != str(not qualified) for row in group.values()):
            raise ValueError('require all treatments to share the interface qualification')
        if not qualified:
            if any(row['gain'] or any(int(row[field]) for field in COST) for row in group.values()):
                raise ValueError('refused controls must spend zero')
            yield key, group
            continue
        if any(len({row[field] for row in group.values()}) != 1 for field in (*COST, 'initial_sha256', 'structure')):
            raise ValueError('require matching interaction counts, scouts and observation schemas')
        if group[study.BASELINE]['structure'] != 'joint_slots':
            same = ('followup_sha256', 'assessment_sha256', 'gain', 'query_sha256')
            if any(len({row[field] for row in group.values()}) != 1 for field in same):
                raise ValueError('other observation schemas must preserve the incumbent exactly')
        for row in group.values():
            gain, queries = float(row['gain']), int(row['queries'])
            first = int(row['first_near_ceiling']) if row['first_near_ceiling'] else None
            if (not isfinite(gain) or not -1. <= gain <= 1.+1e-12
                    or not 0 <= int(row['distinct_queries']) <= queries <= study.QUERIES
                    or not 0 <= int(row['followup_positive']) <= study.QUERIES
                    or (first is not None and not 1 <= first <= study.QUERIES)
                    or row['near_ceiling_by_8'] != str(first is not None and first <= 8)
                    or row['near_ceiling_by_16'] != str(first is not None)):
                raise ValueError('gain and discovery must respect the registered bounds')
            if row['arm'] != study.ACTION and row['mode'] in memory.TOGGLES:
                raise ValueError('only the action-memory treatment may select an executed-command update')
        yield key, group


def chosen(row):
    return row['accepted'] == 'True' and row['selected'] == 'group_memory'


def cells_for(key, groups):
    action_gains = [float(group[study.ACTION]['gain']) for group in groups]
    for arm in study.ARMS:
        rows = [group[arm] for group in groups]
        gains = [float(row['gain']) for row in rows]
        yield dict(family=key[0], law=key[1], arm=arm, draws=len(rows), gain=mean(gains),
                   paired_lift_lower=bounded_lower([a-b for a,b in zip(action_gains, gains, strict=True)]),
                   joint_slots=mean(row['structure']=='joint_slots' for row in rows),
                   measured_positive=mean(int(row['followup_positive']) > 0 for row in rows),
                   by_1=mean(row['first_near_ceiling']=='1' for row in rows),
                   by_8=mean(row['near_ceiling_by_8']=='True' for row in rows),
                   by_16=mean(row['near_ceiling_by_16']=='True' for row in rows),
                   selected=mean(chosen(row) for row in rows),
                   selected_register=mean(chosen(row) and row['mode'] in memory.TOGGLES for row in rows),
                   raw_losses=sum(int(row['raw_losses']) for row in rows))


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every original registered source and the engineering draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(FIXTURE):
        raise ValueError('the engineering draw differs from the registered fixture')
    cohort = defaultdict(list)
    for draw in draws:
        for key, group in read_draw(files[f'draw-{draw}.csv'], draw):
            if draw != study.ENGINEERING:
                cohort[key].append(group)
    if any(len(groups) != len(study.DRAWS) for groups in cohort.values()):
        raise ValueError('require every draw in each registered condition')
    qualifying = {key: groups for key, groups in cohort.items() if groups[0][study.BASELINE]['refused']=='False'}
    cells = [row for key, groups in sorted(qualifying.items()) for row in cells_for(key, groups)]
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    targets = [index[SYNDROME, law, study.ACTION] for law in REGIMES]
    nominated = index[SYNDROME, NOMINATED, study.ACTION]
    lifts = {arm: nominated['gain'] - index[SYNDROME, NOMINATED, arm]['gain'] for arm in (study.BASELINE, study.STATIC)}
    controls = [row for row in cells if row['arm']==study.ACTION and row['family']!=SYNDROME and row['law'] in REGIMES]
    gates = dict(shared_evidence=all(row['joint_slots'] >= .90 for row in targets),
                 frontier=all(row['gain'] >= .80 for row in targets),
                 nominated_lift=min(lifts.values()) >= .20,
                 selected_action_memory=nominated['selected_register'] >= .75,
                 short_budget_discovery=nominated['by_8'] >= .80,
                 preservation=all(row['gain'] >= index[row['family'], row['law'], study.BASELINE]['gain'] - .05
                                  for row in controls),
                 protected_observation=all(row['raw_losses']==0 for row in cells if row['law'] in REGIMES),
                 refusal=len(cohort)-len(qualifying)==2)
    records = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, nominated_lifts=lifts,
                   records=len(records), matched_draws=len(study.DRAWS),
                   adverse_raw_losses=sum(row['raw_losses'] for row in cells if row['law'] not in REGIMES),
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', records)
    write_csv(output/'cells.csv', cells)
    write_json(output/'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument('--check-lock', action='store_true')
    options.add_argument('--seal', action='store_true')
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
