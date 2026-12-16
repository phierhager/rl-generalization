"""Score coherent protected queries against matched public report controls."""

import argparse
from collections import defaultdict
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observed_report_query_development as study
from wide_transfer import observed_report_structure_report as preceding
from wide_transfer.verify import ROOT


BASE = 'observed-report-query-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PARCEL, RECORD = preceding.TARGETS
SOURCES = ('WIDE_TRANSFER_OBSERVED_REPORT_QUERY_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           ENGINEERING.relative_to(ROOT).as_posix(), 'wide_transfer/observed_report_query_development.py',
           'wide_transfer/observed_report_query_report.py', 'wide_transfer/verify_observed_report_query_report.py',
           'wide_transfer/observed-report-structure-development-verification.json')


def manifest():
    return dict(namespace=study.NAMESPACE, engineering=study.ENGINEERING, draws=list(study.DRAWS),
                preceding=preceding.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected report query registration changed')
    return file_hash(LOCK)


def load(draw, path):
    tasks = {(family, law): import_module(name).FAMILIES[family] for name, (family, law, _) in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if int(row['draw']) != draw or key not in tasks or arm not in study.ARMS or arm in records[key]:
            raise ValueError('each record must preserve the original family, law and treatment')
        records[key][arm] = row
    for key, task in tasks.items():
        group = records[key]
        if group.keys() != set(study.ARMS) or any(row['refused'] != str(not task.qualified) for row in group.values()):
            raise ValueError('all arms must reproduce the original deployment scope')
        if task.qualified:
            shared = ('first_sha256', 'early_groups', 'sampled_programs', 'program_sha256')
            if any(len({row[field] for row in group.values()}) != 1 for field in shared):
                raise ValueError('the arms must start from the same fitting histories and matched program pool')
            reference = group[study.REPEATED]
            activated = int(reference['sampled_programs']) >= 2
            for arm, row in group.items():
                if (row['activated'] != str(activated and arm != study.REPEATED)
                        or not 0 <= int(row['followup_positive']) <= study.FOLLOWUP
                        or not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12):
                    raise ValueError('require the registered query allocation and bounded measurement')
                if row['activated'] == 'False' and any(row[field] != reference[field] for field in
                                                        ('followup_sha256', 'selected', 'accepted', 'assessment_sha256')):
                    raise ValueError('unresolved or unused structure must preserve repeated scouting')
        elif any(row['gain'] or any(int(row[field]) for field in ('fit_charge','screen_charge','assessment_charge'))
                 for row in group.values()):
            raise ValueError('refusal must record zero spend')
        yield key, group


def cell(key, cohort):
    outcomes = {arm: [draw[arm] for draw in cohort] for arm in study.ARMS}
    values = {}
    for arm, rows in outcomes.items():
        values.update({f'{field}_{arm}': mean(float(row[field]) for row in rows)
                       for field in ('gain','fit_positive','followup_positive','followup_gain')})
        values[f'found_{arm}'] = mean(int(row['followup_positive']) > 0 for row in rows)
        values[f'found_during_scout_{arm}'] = sum(bool(row['first_positive_reset'])
                                                 and int(row['first_positive_reset']) <= study.SCOUT for row in rows)
        discovery = [int(row['first_positive_reset']) for row in rows if row['first_positive_reset']]
        values[f'mean_first_positive_reset_{arm}'] = mean(discovery) if discovery else None
        values[f'activated_{arm}'] = sum(row['activated'] == 'True' for row in rows)
        values[f'group_deployed_{arm}'] = sum(row['accepted']=='True' and row['selected'].startswith('group_') for row in rows)
    return dict(family=key[0],law=key[1],draws=len(cohort),**values,
                matched_cost=all(all(len({row[field] for row in draw.values()}) == 1 for field in
                                     ('fit_charge','screen_charge','assessment_charge')) for draw in cohort),
                raw_losses=sum(int(row['raw_losses']) for rows in outcomes.values() for row in rows))


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every original engineering and scientific draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('hosted engineering must reproduce the locked fixture')
    matched = defaultdict(list)
    for draw in draws:
        for condition, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[condition].append(group)
    if any(len(group) != len(study.DRAWS) for group in matched.values()):
        raise ValueError('each condition must contain all paired scientific draws')
    refused = [key for key, draws in matched.items() if draws[0][study.REPEATED]['refused'] == 'True']
    cells = {key: cell(key, cohort) for key, cohort in matched.items() if key not in refused}

    def lift(summary, field, arm):
        return summary[f'{field}_{study.COHERENT}'] - summary[f'{field}_{arm}']

    parcel = cells[PARCEL]
    gates = dict(evidence=all(lift(parcel,'found',arm) >= .15 and lift(parcel,'followup_positive',arm) >= .40
                              for arm in (study.REPEATED,study.SCRAMBLED)),
                 gain=lift(parcel,'gain',study.REPEATED) >= .10 and lift(parcel,'gain',study.SCRAMBLED) >= .05,
                 frontier=parcel[f'gain_{study.COHERENT}'] >= .50 and cells[RECORD][f'gain_{study.COHERENT}'] >= .80,
                 preservation=all(lift(summary,'gain',study.REPEATED) >= -.05 for key,summary in cells.items() if key != PARCEL),
                 matched_cost=all(summary['matched_cost'] for summary in cells.values()),
                 scope=all(summary['raw_losses'] == 0 for summary in cells.values()),refusal=len(refused)==4)
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, records=len(rows),
                   refused=sum(row['refused'] == 'True' for row in rows),
                   parcel=parcel, record_linkage=cells[RECORD], resonance=cells[study.previous.RESONANCE_DIAGNOSTIC],
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', rows)
    write_csv(output/'cells.csv', [summary for _, summary in sorted(cells.items())])
    write_json(output/'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument('--check-lock', action='store_true')
    actions.add_argument('--seal', action='store_true')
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
