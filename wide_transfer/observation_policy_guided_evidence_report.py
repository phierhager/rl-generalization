"""Score whether protected comparison selects useful continuation evidence."""

import argparse
from collections import defaultdict
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_policy_guided_evidence_development as study
from wide_transfer.verify import ROOT


BASE = 'observation-policy-guided-evidence-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_POLICY_GUIDED_EVIDENCE_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', ENGINEERING.relative_to(ROOT).as_posix(),
           'wide_transfer/observation_policy_guided_evidence_development.py',
           'wide_transfer/observation_policy_guided_evidence_report.py',
           'wide_transfer/observation-reward-weighted-development-lock.json')
TARGETS = study.credit.acquisition.TARGETS


def manifest():
    return dict(namespace=study.NAMESPACE, draws=list(study.DRAWS), engineering=study.ENGINEERING,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    from wide_transfer import observation_reward_weighted_report as prior

    prior.lock()
    if read_json(LOCK) != manifest():
        raise ValueError('the registered policy-guided evidence comparison changed')
    return file_hash(LOCK)


def load(draw, path):
    tasks = {(family, law): import_module(name).FAMILIES[family] for name, (family, law, _) in study.original.cases(draw, 1)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if int(row['draw']) != draw or key not in tasks or arm not in study.ARMS or arm in records[key]:
            raise ValueError('require the original matched law, draw and arm roster')
        records[key][arm] = row
    for key, task in tasks.items():
        group = records[key]
        if group.keys() != set(study.ARMS) or any(row['refused'] != str(not task.qualified) for row in group.values()):
            raise ValueError('every arm must record the original protected capability result')
        if not task.qualified:
            if any(row['gain'] or int(row['fit_charge']) or int(row['assessment_charge']) for row in group.values()):
                raise ValueError('refusal must leave zero spend and no measured action gain')
            yield key, group
            continue
        if any(not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12 for row in group.values()):
            raise ValueError('score each policy within the registered payoff range')
        matched, guided = group[study.MATCHED], group[study.GUIDED]
        if (len({row['scout_sha256'] for row in group.values()}) != 1 or matched['check_sha256'] != guided['check_sha256']
                or matched['screen_difference'] != guided['screen_difference'] or matched['guided'] != 'False'):
            raise ValueError('compare continuation rules only on the same observed scout and screening evidence')
        lift = guided['screen_difference']
        expected = bool(lift and float(lift) >= study.credit.ADVANTAGE * (1. - task.baseline))
        if guided['guided'] != str(expected):
            raise ValueError('use the preregistered rule for allocating the remaining four resets')
        yield key, group


def score(key, group):
    def lift(field, other):
        return mean(float(draw[study.GUIDED][field]) - float(draw[other][field]) for draw in group)

    cohorts = {f'{field}_{arm}': mean(float(draw[arm][field]) for draw in group)
               for arm in study.ARMS for field in ('gain', 'fit_charge', 'assessment_charge', 'followup_gain', 'followup_positive')}
    return dict(family=key[0], law=key[1], draws=len(group), primary_lift_vs_matched=lift('gain', study.MATCHED),
                primary_lift_vs_fixed=lift('gain', study.FIXED), followup_lift_vs_matched=lift('followup_gain', study.MATCHED),
                guided=sum(row[study.GUIDED]['guided'] == 'True' for row in group),
                completed_comparisons=sum(bool(row[study.GUIDED]['screen_difference']) for row in group),
                matched_cost=all(len({row['fit_charge'] for row in draw.values()}) == 1 for draw in group),
                raw_losses=sum(int(row['raw_losses']) for draw in group for row in draw.values()), **cohorts)


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require each original scientific and engineering draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('the hosted engineering result must reproduce the frozen fixture')
    matched = defaultdict(list)
    for draw in draws:
        for condition, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[condition].append(group)
    if any(len(group) != len(study.DRAWS) for group in matched.values()):
        raise ValueError('each condition must contain all matched fresh draws')
    refused = [key for key, group in matched.items() if group[0][study.FIXED]['refused'] == 'True']
    cells = {key: score(key, group) for key, group in matched.items() if key not in refused}

    def lift_bound(cell):
        return min(cell['primary_lift_vs_matched'], cell['primary_lift_vs_fixed'])

    gates = dict(target_gain=all(lift_bound(cells[key]) >= .05 for key in TARGETS),
                 target_frontier=max(cells[key][f'gain_{study.GUIDED}'] for key in TARGETS) >= .50,
                 preservation=all(lift_bound(cell) >= -.05 for key, cell in cells.items() if key not in TARGETS),
                 matched_cost=all(cell['matched_cost'] for cell in cells.values()),
                 scope=all(cell['raw_losses'] == 0 for cell in cells.values()), refusal=len(refused) == 4)
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, records=len(rows),
                   refused=sum(row['refused'] == 'True' for row in rows),
                   targets={key[0]: cells[key] for key in TARGETS}, sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', rows)
    write_csv(output / 'cells.csv', [cell for _, cell in sorted(cells.items())])
    write_json(output / 'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-lock', action='store_true')
    cli.add_argument('--source', type=Path)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if args.check_lock:
        print(lock())
    elif args.source is None or args.output is None:
        cli.error('provide the source archives and report destination')
    else:
        assemble(args.source, args.output)
