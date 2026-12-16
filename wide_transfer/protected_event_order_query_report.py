"""Register and score protected event-order queries on fresh disclosed draws."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import protected_event_order_queries as study
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'event-order-query-development'
LOCK = ROOT/f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT/f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_EVENT_ORDER_QUERY_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           FIXTURE.relative_to(ROOT).as_posix(), 'wide_transfer/checked_event_order.py',
           'wide_transfer/protected_event_order_queries.py', 'wide_transfer/protected_event_order_query_report.py',
           'wide_transfer/verify_protected_event_order_query.py',
           'wide_transfer/live-report-group-external-verification.json')


def manifest():
    external = study.design.lock()
    receipt = read_json(ROOT/'wide_transfer/live-report-group-external-verification.json')
    if receipt['registration'] != external or receipt['shards'] != 240 or receipt['byte_exact'] != receipt['histories']:
        raise ValueError('require all authenticated results from the disclosed prior panel')
    return dict(namespace=study.NAMESPACE, engineering=study.ENGINEERING, draws=list(study.DRAWS),
                disclosed=external, sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen event-order query comparison changed')
    return file_hash(LOCK)


def load(draw, path):
    roster = {(family, law): study.design.FAMILIES[family] for family, law, _ in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if int(row['draw']) != draw or key not in roster or arm not in study.ARMS or arm in records[key]:
            raise ValueError('each source must preserve the matched family, law, draw and arm')
        records[key][arm] = row
    for key, specification in roster.items():
        group = records[key]
        if group.keys() != set(study.ARMS) or any(row['refused'] != str(not specification.qualified) for row in group.values()):
            raise ValueError('the original capability checks apply to every arm')
        if specification.qualified:
            for field in ('initial_sha256', 'bank_sha256', 'ordered'):
                if len({row[field] for row in group.values()}) != 1:
                    raise ValueError('all treatments must share the first scouts and candidate bank')
            for arm, row in group.items():
                planned = int(row['ordered_queries'])
                if (not 0 <= planned <= study.QUERIES
                        or not 0 <= int(row['followup_positive']) <= study.QUERIES
                        or not isfinite(float(row['gain'])) or not -1. <= float(row['gain']) <= 1. + 1e-12
                        or arm == study.REPEAT and planned
                        or row['ordered'] == 'False' and planned
                        or row['identified'] == 'True' and (row['surviving'] != '1' or int(row['total_positive']) == 0)
                        or row['ordered_nomination'] == 'True' and int(row['total_positive']) == 0):
                    raise ValueError('require bounded matched evidence and positive support for an ordered nomination')
                if row['ordered'] == 'False' and any(row[field] != group[study.REPEAT][field]
                                                       for field in ('followup_sha256', 'assessment_sha256', 'gain')):
                    raise ValueError('unsupported structure must give the same repeated scout and candidate decision')
        elif any(row['gain'] or any(int(row[f]) for f in ('fit_charge','screen_charge','assessment_charge'))
                 for row in group.values()):
            raise ValueError('missing protection must refuse at zero spend')
        yield key, group


def cell(key, cohort):
    output = dict(family=key[0], law=key[1], draws=len(cohort))
    for arm in study.ARMS:
        measured = [group[arm] for group in cohort]
        output.update({f'{field}_{arm}': mean(float(row[field]) for row in measured)
                       for field in ('gain', 'followup_positive', 'ordered_queries')})
        output.update({f'{field}_{arm}': mean(row[field] == 'True' for row in measured)
                       for field in ('identified', 'ordered', 'ordered_nomination')})
        output[f'payout_found_{arm}'] = mean(int(row['followup_positive']) > 0 for row in measured)
        output[f'group_release_{arm}'] = mean(row['selected'] == 'group_ordered' and row['accepted'] == 'True'
                                             for row in measured)
    output['matched_cost'] = all(len({row[field] for row in group.values()}) == 1 for group in cohort
                                 for field in ('fit_charge', 'screen_charge', 'assessment_charge'))
    output['raw_losses'] = sum(int(row['raw_losses']) for group in cohort for row in group.values())
    return output


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require the original engineering and every scientific draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(FIXTURE):
        raise ValueError('the engineering fixture must reproduce byte for byte')
    matched = defaultdict(list)
    for draw in draws:
        for key, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[key].append(group)
    if any(len(groups) != len(study.DRAWS) for groups in matched.values()):
        raise ValueError('each condition must include all registered draws')
    refused = [key for key, groups in matched.items() if groups[0][study.REPEAT]['refused'] == 'True']
    cells = {key: cell(key, groups) for key, groups in matched.items() if key not in refused}
    ordinary = {key: value for key, value in cells.items() if key[1] in REGIMES}
    motif = study.design.catalogue()[0].MOTIF
    target = [ordinary[motif, law] for law in REGIMES]

    def contrast(field, against):
        return mean(row[f'{field}_{study.ADAPTIVE}'] - row[f'{field}_{against}'] for row in target)

    paired = [mean(float(matched[motif, law][i][study.ADAPTIVE]['gain']) -
                   float(matched[motif, law][i][study.FIXED]['gain']) for law in REGIMES)
              for i in range(len(study.DRAWS))]
    gates = dict(
        structure=all(row[f'ordered_{study.ADAPTIVE}'] >= .80 for row in target),
        identification=contrast('identified', study.FIXED) >= .10,
        gain=contrast('gain', study.FIXED) >= .10 and contrast('gain', study.REPEAT) >= .20,
        frontier=all(row[f'gain_{study.ADAPTIVE}'] >= .80 for row in target),
        preservation=all(min(row[f'gain_{study.ADAPTIVE}'], row[f'gain_{study.FIXED}']) >=
                         row[f'gain_{study.REPEAT}'] - .05 for key, row in ordinary.items() if key[0] != motif),
        cost=all(row['matched_cost'] for row in cells.values()),
        scope=all(row['raw_losses'] == 0 for row in cells.values()),
        refusal=len(refused)==2,
    )
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, records=len(rows),
                   refusal_records=sum(row['refused']=='True' for row in rows), paired_gain_lower=bounded_lower(paired),
                   mean_lift_vs_fixed=contrast('gain', study.FIXED), mean_lift_vs_repeat=contrast('gain', study.REPEAT),
                   mean_identification_lift=contrast('identified', study.FIXED), motif=target,
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', rows)
    write_csv(output/'cells.csv', [row for _, row in sorted(cells.items())])
    write_json(output/'verdict.json', verdict)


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
        cli.error('provide the archived source directory and report destination')
