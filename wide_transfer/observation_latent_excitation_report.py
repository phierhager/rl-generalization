"""Verify matched data and score the registered exploration and history changes."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_latent_excitation_development as study
from wide_transfer.observation_binding_transfer_tasks import PARCEL
from wide_transfer.observation_refit_transfer_tasks import LINKAGE
from wide_transfer.verify import ROOT


BASE = 'observation-latent-excitation-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ENGINEERING = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_LATENT_EXCITATION_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml',
           ENGINEERING.relative_to(ROOT).as_posix(),
           'wide_transfer/observation_latent_excitation_development.py',
           'wide_transfer/observation_latent_excitation_report.py',
           'wide_transfer/repeated_history_assignment_development.py',
           'wide_transfer/retained_reading_assignment_development.py',
           'wide_transfer/paired_history_assignment_study.py',
           'wide_transfer/history_return_contrast_development.py',
           'wide_transfer/stream_history_development.py',
           'wide_transfer/first_disagreement_comparison.py',
           'wide_transfer/discovery_reset_scope_study.py',
           'wide_transfer/observation_binding_transfer_tasks.py',
           'wide_transfer/observation_refit_transfer_tasks.py',
           'wide_transfer/public_cue_transfer_external_tasks.py')
FIT, ASSESS = study.FIT, study.ASSESS
TARGETS = ((PARCEL, 'observation'), (LINKAGE, 'observation'))
BEHAVIOR, MEMORY, LONG_ORIGINAL, EXPLORE, COMBINED, LONG_COMBINED, WITNESS, LONG_WITNESS = study.ARMS


def manifest():
    return dict(namespace=study.NAMESPACE, draws=list(study.DRAWS), engineering=study.ENGINEERING,
                sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered exploration and history comparison changed')
    return file_hash(LOCK)


def cells_for_draw(draw, path):
    conditions = {(family, law) for _, (family, law, _) in study.cases(draw, 1)}
    expected = set(product(conditions, study.ARMS))
    groups = defaultdict(dict)
    rows = read_csv(path)
    if len(rows) != len(expected):
        raise ValueError(f'expected all matched arms in draw {draw}')
    for row in rows:
        condition = row['family'], row['law']
        arm = row['assignment'], row['representation'], row['evidence']
        if int(row['draw']) != draw or (condition, arm) not in expected or arm in groups[condition]:
            raise ValueError('every record must preserve its registered draw and treatment')
        groups[condition][arm] = row
    for condition in conditions:
        arms = groups[condition]
        refusal = condition[0] in (study.disclosed.REFUSAL, study.recent.REFUSAL)
        for row in arms.values():
            if row['refused'] != str(refusal):
                raise ValueError('the measured interface refusal must agree across all treatments')
            if refusal:
                if any(int(row[field]) for field in ('fit_charge', 'assessment_charge')) or row['gain']:
                    raise ValueError('refusal must leave zero spend and no assessed candidate')
            elif (not isfinite(float(row['gain'])) or float(row['gain']) > 1. + 1e-12
                  or not 0 <= int(row['above_reference_fit']) <= FIT or not 0 <= int(row['raw_losses']) <= ASSESS
                  or min(int(row['fit_charge']), int(row['assessment_charge'])) <= 0
                  or any(len(bytes.fromhex(row[field])) != sha256().digest_size
                         for field in ('fit_sha256', 'assessment_sha256'))):
                raise ValueError('every scored policy requires complete and valid protected outcomes')
        if not refusal:
            for matched in ((BEHAVIOR, MEMORY, LONG_ORIGINAL), (EXPLORE, COMBINED, LONG_COMBINED, WITNESS, LONG_WITNESS)):
                if any(len({arms[arm][field] for arm in matched}) != 1
                       for field in ('fit_charge', 'fit_sha256', 'above_reference_fit', 'mean_fit_gain', 'max_fit_gain',
                                     'witness_direction_energy')):
                    raise ValueError('each representation contrast must reuse the same fitting evidence')
        yield condition, arms


def score(condition, matched):
    gains = {arm: [float(row[arm]['gain']) for row in matched] for arm in study.ARMS}

    def lift(first, second):
        return mean(new - prior for new, prior in zip(gains[first], gains[second], strict=True))

    raw_rate = mean(int(row[BEHAVIOR]['above_reference_fit']) / FIT for row in matched)
    coordinated_rate = mean(int(row[EXPLORE]['above_reference_fit']) / FIT for row in matched)
    evidence = {f'{field}_{name}': mean(float(row[arm][field]) for row in matched)
                for field in ('mean_fit_gain', 'max_fit_gain', 'witness_direction_energy')
                for name, arm in (('original', BEHAVIOR), ('coordinated', EXPLORE))}
    return dict(family=condition[0], law=condition[1], draws=len(matched),
                above_reference_original=raw_rate, above_reference_coordinated=coordinated_rate,
                gain_original=mean(gains[BEHAVIOR]), gain_memory=mean(gains[MEMORY]),
                gain_coordinated=mean(gains[EXPLORE]), gain_both=mean(gains[COMBINED]), gain_witness_fit=mean(gains[WITNESS]),
                gain_long_original=mean(gains[LONG_ORIGINAL]), gain_long_combined=mean(gains[LONG_COMBINED]),
                gain_long_witness_fit=mean(gains[LONG_WITNESS]), long_vs_short=lift(LONG_COMBINED, COMBINED),
                both_vs_original=lift(COMBINED, BEHAVIOR), both_vs_memory=lift(COMBINED, MEMORY),
                both_vs_coordinated=lift(COMBINED, EXPLORE), interaction=lift(COMBINED, EXPLORE) - lift(MEMORY, BEHAVIOR),
                fit_charge_original=mean(int(row[BEHAVIOR]['fit_charge']) for row in matched),
                fit_charge_coordinated=mean(int(row[EXPLORE]['fit_charge']) for row in matched),
                assessment_charge_original=mean(int(row[BEHAVIOR]['assessment_charge']) for row in matched),
                assessment_charge_both=mean(int(row[COMBINED]['assessment_charge']) for row in matched),
                raw_losses=sum(int(row[arm]['raw_losses']) for row in matched for arm in study.ARMS), **evidence)


def assemble(source, output):
    registration = lock()
    files = sorted(source.rglob('draw-*.csv'))
    by_name = {path.name: path for path in files}
    draws = (study.ENGINEERING, *study.DRAWS)
    if len(by_name) != len(files) or set(by_name) != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every registered development and engineering shard')
    if file_hash(by_name[f'draw-{study.ENGINEERING}.csv']) != file_hash(ENGINEERING):
        raise ValueError('the hosted engineering fixture must reproduce the frozen original')
    matched = defaultdict(list)
    for draw in draws:
        for key, group in cells_for_draw(draw, by_name[f'draw-{draw}.csv']):
            if draw != study.ENGINEERING:
                matched[key].append(group)
    if any(len(group) != len(study.DRAWS) for group in matched.values()):
        raise ValueError('require each scored condition on every registered draw')
    refusals = {key: group for key, group in matched.items() if group[0][BEHAVIOR]['refused'] == 'True'}
    cells = {key: score(key, group) for key, group in matched.items() if key not in refusals}
    excitation = {key: cells[key]['above_reference_coordinated'] - cells[key]['above_reference_original'] for key in TARGETS}

    def useful(cell):
        return cell['gain_both'] >= .10 and min(cell['both_vs_memory'], cell['both_vs_coordinated']) >= .05

    gates = dict(parcel_excitation=excitation[TARGETS[0]] >= .06,
                 joint_recovery=all(useful(cells[key]) for key in TARGETS),
                 short_witness_capacity=all(cells[key]['gain_witness_fit'] >= .80 for key in TARGETS),
                 longer_witness_capacity=all(cells[key]['gain_long_witness_fit'] >= .80 for key in TARGETS),
                 preservation=all(cell['both_vs_original'] >= -.05 for key, cell in cells.items() if key not in TARGETS),
                 matched_cost=all(row[BEHAVIOR]['fit_charge'] == row[COMBINED]['fit_charge']
                                  for key, group in matched.items() if key not in refusals for row in group),
                 scope=all(cell['raw_losses'] == 0 for cell in cells.values()), refusal=len(refusals) == 4)
    rows = [row for draw in study.DRAWS for row in read_csv(by_name[f'draw-{draw}.csv'])]
    verdict = dict(gates=gates, passed=all(gates.values()), registration=registration,
                   records=len(rows), draws=len(study.DRAWS), refusal_records=sum(len(group) for group in refusals.values()) * len(study.ARMS),
                   targets={family: dict(excitation_lift=excitation[family, law], **cells[family, law]) for family, law in TARGETS},
                   declined=[dict(family=family, law=law, lift=cell['both_vs_original'])
                             for (family, law), cell in sorted(cells.items()) if cell['both_vs_original'] < -.05],
                   sources={path.name: file_hash(path) for path in files})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', rows)
    write_csv(output / 'cells.csv', [cell for _, cell in sorted(cells.items())])
    write_json(output / 'verdict.json', verdict)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-lock', action='store_true')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.check_lock:
        print(lock())
    elif args.source is None or args.output is None:
        parser.error('provide both the registered shards and a report destination')
    else:
        assemble(args.source, args.output)
