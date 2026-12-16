"""Score reward-weighted action credit on matched protected trajectory logs."""

import argparse
from collections import defaultdict
from importlib import import_module
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_reward_weighted_development as study
from wide_transfer.verify import ROOT


BASE = 'observation-reward-weighted-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_REWARD_WEIGHTED_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', ENGINEERING.relative_to(ROOT).as_posix(),
           'wide_transfer/observation_reward_weighted_development.py', 'wide_transfer/observation_reward_weighted_report.py',
           'wide_transfer/observation_payoff_binding_development.py', 'wide_transfer/history_return_teacher_diagnostic.py',
           'wide_transfer/observation-memory-lag-development-lock.json')
LOGGERS = study.acquisition.POOLED, study.acquisition.SHORT, study.acquisition.BALANCED
REPRESENTATIONS = study.original.DECAY, study.original.MEMORY, study.original.LONG
TARGETS = study.acquisition.TARGETS
MAIN = study.acquisition.BALANCED, study.original.LONG, study.SCREENED
SAME_DATA = study.acquisition.BALANCED, study.original.LONG, study.RETURN
EARLIER = study.acquisition.SHORT, study.original.MEMORY, study.RETURN
ALIGNED = study.acquisition.ALIGNED, study.original.LONG, study.SUCCESS


def manifest():
    return dict(namespace=study.NAMESPACE, engineering=study.ENGINEERING, draws=list(study.DRAWS),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    from wide_transfer import observation_memory_lag_report as prior

    prior.lock()
    if read_json(LOCK) != manifest():
        raise ValueError('the registered reward-credit comparison changed')
    return file_hash(LOCK)


def load(draw, path):
    cases = {(family, law): import_module(name).FAMILIES[family].baseline
             for name, (family, law, _) in study.original.cases(draw, 1)}
    expected = {key: set(product((*LOGGERS, study.acquisition.ALIGNED) if key in TARGETS else LOGGERS,
                                 REPRESENTATIONS, (study.RETURN, study.SUCCESS))) | {MAIN} for key in cases}
    records = defaultdict(dict)
    for row in read_csv(path):
        condition = row['family'], row['law']
        arm = row['logger'], row['representation'], row['credit']
        if (int(row['draw']) != draw or row['evidence'] != study.original.TERMINAL or arm not in expected.get(condition, ())
                or arm in records[condition]):
            raise ValueError('every record must match one registered protected treatment')
        records[condition][arm] = row
    for key, arms in expected.items():
        group = records[key]
        refused = key[1] not in ('stationary', 'observation')
        if group.keys() != arms or any(row['refused'] != str(refused) for row in group.values()):
            raise ValueError('each condition must supply every matched treatment and scope determination')
        for (logger, representation, credit), row in group.items():
            if refused:
                if (any(int(row[charge]) for charge in ('fit_charge', 'assessment_charge')) or row['gain']
                        or int(row['screen_charge'] or 0)):
                    raise ValueError('refusal must leave zero measured spend and no fitted gain')
                continue
            original = group[logger, representation, study.RETURN]
            if (not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12
                    or any(row[field] != original[field] for field in ('fit_charge', 'fit_sha256', 'above_reference_fit',
                                                                       'mean_fit_gain', 'max_fit_gain'))):
                raise ValueError('the two credit rules must reuse the same complete fitting evidence')
            if credit == study.SCREENED:
                before, after = float(row['screen_return']), float(row['screen_weighted'])
                margin = study.ADVANTAGE * (1. - cases[key])
                selected = study.SUCCESS if after - before >= margin else study.RETURN
                comparator = group[logger, representation, selected]
                if (not 0. <= min(before, after) <= max(before, after) <= 1. or int(row['screen_charge']) <= 0
                        or row['selected_credit'] != selected
                        or any(row[field] != comparator[field] for field in ('assessment_sha256', 'gain', 'raw_losses'))):
                    raise ValueError('record the frozen screen decision and its independent assessment exactly')
        yield key, group


def cell(condition, group):
    gains = {arm: [float(row[arm]['gain']) for row in group] for arm in group[0]}

    def lift(left, right):
        return mean(new - prior for new, prior in zip(gains[left], gains[right], strict=True))

    result = dict(family=condition[0], law=condition[1], draws=len(group), primary_gain=mean(gains[MAIN]),
                  primary_lift_vs_matched=lift(MAIN, SAME_DATA), primary_lift_vs_earlier=lift(MAIN, EARLIER),
                  raw_losses=sum(int(row[arm]['raw_losses']) for row in group for arm in gains if arm != MAIN),
                  selected_weighted=sum(row[MAIN]['selected_credit'] == study.SUCCESS for row in group),
                  mean_screen_charge=mean(int(row[MAIN]['screen_charge']) for row in group),
                  fitting_charges_match=all(len({r['fit_charge'] for r in row.values()}) == 1 for row in group))
    if ALIGNED in gains:
        result.update(aligned_gain=mean(gains[ALIGNED]), aligned_lift=lift(ALIGNED, (*ALIGNED[:-1], study.RETURN)))
    result.update({f'gain_{"_".join(arm)}': mean(gains[arm]) for arm in sorted(gains)})
    return result


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('provide every registered scientific and engineering draw')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('the hosted engineering fixture differs from the frozen original')
    matched = defaultdict(list)
    for draw in draws:
        for condition, group in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[condition].append(group)
    if any(len(group) != len(study.DRAWS) for group in matched.values()):
        raise ValueError('each condition must use the same complete drawing roster')
    refusals = {key for key in matched if key[1] not in ('stationary', 'observation')}
    scores = {key: cell(key, group) for key, group in matched.items() if key not in refusals}
    targets = [scores[key] for key in TARGETS]
    gates = dict(task_independent_gain=all(r['primary_gain'] >= .50 and r['primary_lift_vs_matched'] >= .10
                                           and r['primary_lift_vs_earlier'] >= .05 for r in targets),
                 aligned_capacity=all(r['aligned_gain'] >= .80 and r['aligned_lift'] >= .15 for r in targets),
                 preservation=all(min(r['primary_lift_vs_matched'], r['primary_lift_vs_earlier']) >= -.05
                                  for key, r in scores.items() if key not in TARGETS),
                 matched_cost=all(r['fitting_charges_match'] for r in scores.values()),
                 scope=all(r['raw_losses'] == 0 for r in scores.values()), refusal=len(refusals) == 4)
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, draws=len(study.DRAWS),
                   records=len(rows), refused=sum(row['refused'] == 'True' for row in rows),
                   primary_frontier={f'gain_{n}': sum(row['primary_gain'] >= n / 100 for row in scores.values()) for n in (80, 90)},
                   targets={r['family']: r for r in targets}, sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', rows)
    write_csv(output / 'cells.csv', [value for _, value in sorted(scores.items())])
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
        cli.error('provide source archives and a report destination')
    else:
        assemble(args.source, args.output)
