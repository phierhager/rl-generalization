"""Verify the frozen live binding cohort and combine its independently stored draws."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_binding_live_development as study
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'observation-binding-live-development'
LOCK = ROOT / 'wide_transfer' / f'{BASE}-lock.json'
ENGINEERING, FIRST_DRAW, DRAWS = 2289299, 2289300, 8
SOURCES = ('WIDE_TRANSFER_LIVE_OBSERVATION_BINDING_DEVELOPMENT.md',
           '.github/workflows/wide-transfer-observation-binding-live-development.yml',
           'wide_transfer/verify_live_observation_binding.py', 'wide_transfer/observation_binding_live_development.py',
           'wide_transfer/observation_binding_development.py', 'wide_transfer/first_disagreement_comparison.py',
           'wide_transfer/observation-binding-development.csv', 'wide_transfer/history_refinement_live_development.py',
           'wide_transfer/prefix-comparison-transfer-external-lock.json',
           'wide_transfer/public-cue-transfer-qualification-lock.json', 'wide_transfer/guarded-native-requirements.txt')
ENGINEERING_HASH = 'b8a85bd24c2c1104144a972cde815d076762b43eb830ac6ea06f79cff70ccee0'


def manifest():
    return dict(first_draw=FIRST_DRAW, draws=DRAWS, engineering=ENGINEERING, engineering_sha256=ENGINEERING_HASH,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the disclosed cohort and comparison code must match the frozen registration')
    return file_hash(LOCK)


def key(row):
    return row['family'], row['law'], int(row['draw']), row['arm']


def roster(draw, count):
    return [(family, law, number, arm) for _, (family, law, number) in study.binding.cases(draw, count)
            for arm in study.ARMS]


def validated(path, draw):
    rows = read_csv(path)
    if [key(row) for row in rows] != roster(draw, 1) or any(len(row['trace_sha256']) != 64 for row in rows):
        raise ValueError('each draw must record the complete registered family, law, arm and service history roster')
    return rows


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law'], row['arm']].append(row)
    cells = []
    phases = 'early', 'sampled', 'final', 'cumulative'
    losses = 'raw', 'paid', 'scope', 'assessment_loss'
    for (family, law, arm), cohort in groups.items():
        control = groups[family, law, study.COLD]
        refused = sum(row['refused'] == 'True' and int(row['spent']) == 0 for row in cohort)
        base = dict(family=family, law=law, arm=arm, draws=len(cohort), zero_spend_refusals=refused)
        if law in ('unspecified', 'misdeclared'):
            cells.append(base)
            continue
        if any(row['refused'] != 'False' for row in cohort):
            raise ValueError('protected conditions must supply live outcomes')
        values = {phase: mean(float(row[phase]) for row in cohort) for phase in phases}
        lift = {f'{phase}_lift': values[phase] - mean(float(row[phase]) for row in control) for phase in phases}
        new_loss = sum(any(row[name] == 'True' and baseline[name] == 'False' for name in losses)
                       for row, baseline in zip(cohort, control, strict=True))
        delays = [int(row['repair_delay']) for row in cohort if row['repair_delay']]
        cells.append(dict(base, **values, **lift, new_loss_histories=new_loss, fresh_repairs=len(delays),
                          mean_repair_delay=mean(delays) if delays else None,
                          **{name: sum(int(row[name]) for row in cohort) for name in
                             ('bound_approved', 'bound_repaired', 'binding_charge', 'fit_charge', 'audit_charge')},
                          **{f'{name}_histories': sum(row[name] == 'True' for row in cohort) for name in losses}))
    tested = [cell for cell in cells if cell['arm'] == study.CHECK and 'final' in cell]
    supported = [cell for cell in tested if cell['law'] == 'observation'
                 and min(cell['sampled_lift'], cell['final_lift']) >= .05]
    gates = dict(observation_lift=len(supported) >= 2,
                 late_oracle_80=any(min(cell['sampled'], cell['final']) >= .80 for cell in supported),
                 preservation=all(min(cell['sampled_lift'], cell['final_lift']) >= -.05 for cell in tested
                                  if cell['law'] in REGIMES and cell['law'] != 'observation'),
                 harm=all(cell['new_loss_histories'] == 0 for cell in tested),
                 refusal=all(cell['zero_spend_refusals'] == cell['draws'] for cell in cells if 'final' not in cell))
    verdict = dict(gates=gates, passed=all(gates.values()), supported=[cell['family'] for cell in supported],
                   verified_arms=len(rows))
    return cells, verdict


def combine(sources, output):
    label = verify()
    paths = tuple(sources.rglob('draw-*.csv'))
    by_draw = {int(path.stem.split('-')[1]): path for path in paths}
    expected = set(range(FIRST_DRAW, FIRST_DRAW + DRAWS)) | {ENGINEERING}
    if len(paths) != len(expected) or set(by_draw) != expected:
        raise ValueError('the report requires each registered draw and the engineering replay')
    if file_hash(by_draw[ENGINEERING]) != ENGINEERING_HASH:
        raise ValueError('hosted engineering did not reproduce the pre-registered local evidence')
    validated(by_draw[ENGINEERING], ENGINEERING)
    rows = {key(row): row for draw in sorted(expected - {ENGINEERING}) for row in validated(by_draw[draw], draw)}
    selected = [rows[identity] for identity in roster(FIRST_DRAW, DRAWS)]
    cells, verdict = report(selected)
    receipts = [dict(draw=draw, sha256=file_hash(path), engineering=draw == ENGINEERING)
                for draw, path in sorted(by_draw.items())]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'outcomes.csv', selected)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'draw-receipts.csv', receipts)
    write_json(output / 'verdict.json', dict(verdict, registration=label, outcomes_sha256=file_hash(output / 'outcomes.csv')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--verify', action='store_true')
    operation.add_argument('--assemble', nargs=2, type=Path, metavar=('SOURCES', 'OUTPUT'))
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    elif args.verify:
        print(verify())
    else:
        combine(*args.assemble)
