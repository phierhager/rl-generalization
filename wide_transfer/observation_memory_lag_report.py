"""Score the frozen comparison of protected memory-lag assignments."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_memory_lag_development as study
from wide_transfer.verify import ROOT


BASE = 'observation-memory-lag-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_MEMORY_LAG_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml', ENGINEERING.relative_to(ROOT).as_posix(),
           'wide_transfer/observation_memory_lag_development.py', 'wide_transfer/observation_memory_lag_report.py',
           'wide_transfer/observation-latent-excitation-development-lock.json')
LOGGERS = study.POOLED, study.SHORT, study.BALANCED
TERMINAL, TEACHER = study.original.TERMINAL, study.original.TEACHER
LONG, SHORT = study.original.LONG, study.original.MEMORY
ARM_KEYS = {logger: {(representation, evidence) for source, representation, evidence in study.original.ARMS
                    if source == (study.original.RAW if logger == study.POOLED else study.original.PAIRED)}
            for logger in (*LOGGERS, study.ALIGNED)}


def manifest():
    return dict(namespace=study.NAMESPACE, lags=list(study.LAGS), draws=list(study.DRAWS), engineering=study.ENGINEERING,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    from wide_transfer import observation_latent_excitation_report as prior

    prior.lock()
    if read_json(LOCK) != manifest():
        raise ValueError('the registered memory-lag comparison changed')
    return file_hash(LOCK)


def load(draw, path):
    conditions = {(family, law) for _, (family, law, _) in study.original.cases(draw, 1)}
    arms = {(family, law): {(logger, *key) for logger in (*LOGGERS, study.ALIGNED) for key in ARM_KEYS[logger]
                          if logger != study.ALIGNED or (family, law) in study.TARGETS} for family, law in conditions}
    records = defaultdict(dict)
    for row in read_csv(path):
        condition = row['family'], row['law']
        arm = row['logger'], row['representation'], row['evidence']
        assignment = study.original.RAW if row['logger'] == study.POOLED else study.original.PAIRED
        if (int(row['draw']) != draw or row['assignment'] != assignment
                or arm not in arms.get(condition, ()) or arm in records[condition]):
            raise ValueError('every row must match one registered draw, law and treatment')
        records[condition][arm] = row
    for condition, expected in arms.items():
        groups = records[condition]
        refusal = condition[0] in (study.original.disclosed.REFUSAL, study.original.recent.REFUSAL)
        if groups.keys() != expected or any(row['refused'] != str(refusal) for row in groups.values()):
            raise ValueError('each condition requires the same authenticated capability decision across its treatments')
        if refusal:
            if any(int(row['fit_charge']) or int(row['assessment_charge']) or row['gain'] for row in groups.values()):
                raise ValueError('an unavailable scope must refuse before any interaction')
        else:
            for logger in {arm[0] for arm in expected}:
                same_log = [row for arm, row in groups.items() if arm[0] == logger]
                if (len({row['fit_sha256'] for row in same_log}) != 1
                        or any(not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12 for row in same_log)
                        or min(int(row['fit_charge']) for row in same_log) <= 0):
                    raise ValueError('each policy basis must be fitted to the same documented protected log')
        yield condition, groups


def summarize(condition, draws):
    options = set(draws[0])
    gains = {arm: [float(row[arm]['gain']) for row in draws] for arm in options}

    def paired_lift(new, old, representation):
        return mean(a - b for a, b in zip(gains[new, representation, TERMINAL], gains[old, representation, TERMINAL], strict=True))

    summary = dict(family=condition[0], law=condition[1], draws=len(draws),
                   paired_long_vs_short=paired_lift(study.BALANCED, study.SHORT, LONG),
                   paired_long_vs_pooled=paired_lift(study.BALANCED, study.POOLED, LONG),
                   paired_short_vs_short=paired_lift(study.BALANCED, study.SHORT, SHORT),
                   paired_short_vs_pooled=paired_lift(study.BALANCED, study.POOLED, SHORT),
                   raw_losses=sum(int(row[arm]['raw_losses']) for arm in options for row in draws),
                   matched_cost=all(len({arm['fit_charge'] for arm in row.values()}) == 1 for row in draws))
    summary.update({f'gain_{logger}_{representation}_{evidence}': mean(gains[logger, representation, evidence])
                    for logger, representation, evidence in sorted(options)})
    loggers = sorted({arm[0] for arm in options})
    summary.update({f'{field}_{logger}': mean(float(row[logger, LONG, TERMINAL][field]) for row in draws)
                    for logger in loggers for field in ('mean_fit_gain', 'max_fit_gain', 'witness_direction_energy',
                                                        'above_reference_fit', 'fit_charge', 'assessment_charge')})
    return summary


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(files) != len(paths) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require all engineered and registered fresh draws')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('hosted engineering must reproduce the registered fixture')
    cells = defaultdict(list)
    for draw in draws:
        for condition, arms in load(draw, files[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                cells[condition].append(arms)
    if any(len(group) != len(study.DRAWS) for group in cells.values()):
        raise ValueError('every cell must contain the complete matched roster')
    refusal = {key: batch for key, batch in cells.items() if key[1] not in ('stationary', 'observation')}
    scores = {key: summarize(key, batch) for key, batch in cells.items() if key not in refusal}
    parcel, linkage = (scores[key] for key in study.TARGETS)

    def aligned_lift(cell, field, suffix=''):
        return cell[f'{field}_{study.ALIGNED}{suffix}'] - max(cell[f'{field}_{logger}{suffix}'] for logger in LOGGERS)

    gains = f'_{LONG}_{TERMINAL}'
    gates = dict(linkage_gain=min(linkage['paired_long_vs_short'], linkage['paired_long_vs_pooled']) >= .05,
                 parcel_preservation=min(parcel['paired_short_vs_short'], parcel['paired_short_vs_pooled']) >= -.05,
                 ordinary_preservation=all(min(cell['paired_long_vs_short'], cell['paired_long_vs_pooled']) >= -.05
                                           for key, cell in scores.items() if key not in study.TARGETS),
                 aligned_information=all(aligned_lift(cell, 'mean_fit_gain') >= .10 for cell in (parcel, linkage)),
                 aligned_linkage_credit=aligned_lift(linkage, 'gain', gains) >= .15,
                 matched_cost=all(cell['matched_cost'] for cell in scores.values()),
                 scope=all(cell['raw_losses'] == 0 for cell in scores.values()), refusal=len(refusal) == 4)
    rows = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, gates=gates, passed=all(gates.values()), draws=len(study.DRAWS), records=len(rows),
                   refused=sum(row['refused'] == 'True' for row in rows),
                   targets={cell['family']: cell for cell in (parcel, linkage)},
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', rows)
    write_csv(output / 'cells.csv', [score for _, score in sorted(scores.items())])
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
