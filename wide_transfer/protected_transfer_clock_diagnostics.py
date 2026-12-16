"""Separate the published transfer gain shortfall at each evaluation clock."""

import argparse
from collections import defaultdict
from csv import DictReader
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json


CLOCKS = 'early', 'sampled', 'final'
STAGES = 'active', 'gain', 'positive_assignment', 'raw_gain_when_assigned', 'gain_if_inactive_were_oracle'
DEFICITS = 'inactive_gap', 'unassigned_active_gap', 'assigned_policy_gap', 'partial_assignment_gap'


def estimate(row, clock):
    active, gain, assigned, raw, optimistic = (row[f'{clock}_{field}'] for field in STAGES)
    draws = int(row['draws'])
    if not 0 <= int(assigned) <= int(active) <= draws or draws < 1 or bool(int(assigned)) != bool(raw):
        raise ValueError('the authenticated scoring table needs valid nested availability counts')
    active, assigned = int(active) / draws, int(assigned) / draws
    gain = float(gain)
    full_assignment = assigned * float(raw) if raw else 0.
    gaps = (1. - active, active - assigned, assigned - full_assignment, full_assignment - gain)
    if not isclose(gain + gaps[0], float(optimistic), abs_tol=1e-12):
        raise ValueError('the reported oracle substitution does not match its exposure denominator')
    return dict(clock=clock, gain=gain, active_share=active, positive_assignment_share=assigned,
                **dict(zip(DEFICITS, gaps, strict=True)), replace_inactive_with_oracle=gain + gaps[0],
                all_assigned_and_unserved_at_oracle=full_assignment + 1. - assigned)


def published_rows(root):
    with (root / 'protected-research-ledger.csv').open(encoding='utf-8', newline='') as stream:
        panels = defaultdict(dict)
        for row in DictReader(stream):
            panels[row['panel']][row['family'], row['regime'], row['primary_arm']] = row
    required = {f'{clock}_{field}' for clock in CLOCKS for field in STAGES}
    for panel, cases in sorted(panels.items()):
        source = root / f'{panel}-stages.csv'
        if not source.is_file():
            continue
        with source.open(encoding='utf-8', newline='') as stream:
            records = DictReader(stream)
            if not required <= set(records.fieldnames):
                continue
            rows = [row for row in records if (row['family'], row['law'], row['arm']) in cases]
        roster = {(row['family'], row['law'], row['arm']) for row in rows}
        if roster != cases.keys() or len(roster) != len(rows):
            raise ValueError(f'{panel} needs a unique diagnostic record for each primary first assessment')
        digest = file_hash(source)
        for row in rows:
            key = row['family'], row['law'], row['arm']
            cell = cases[key]
            if int(row['draws']) != int(cell['draws']):
                raise ValueError(f'{panel} changed its matched draw count')
            common = dict(panel=panel, family=row['family'], law=row['law'], arm=row['arm'], draws=int(row['draws']),
                          source=source.name, source_sha256=digest, joint_80=cell['joint_80'] == 'True')
            for clock in CLOCKS:
                yield dict(common, **estimate(row, clock))


def describe(rows):
    if not rows:
        raise ValueError('provide at least one authenticated gain snapshot')
    return dict(conditions=len(rows), families=len({row['family'] for row in rows}),
                studies=len({row['panel'] for row in rows}),
                mean_gain=mean(row['gain'] for row in rows),
                mean_gaps={name: mean(row[name] for row in rows) for name in DEFICITS},
                point_gain_80=sum(row['gain'] >= .80 for row in rows),
                point_shortfall_with_inactive_oracle=sum(row['replace_inactive_with_oracle'] < .80 for row in rows),
                point_shortfall_with_unserved_oracle=sum(row['all_assigned_and_unserved_at_oracle'] < .80 for row in rows),
                joint_late_80=sum(row['joint_80'] for row in rows))


def report(root, output):
    rows = list(published_rows(root))
    by_clock = {clock: describe([row for row in rows if row['clock'] == clock]) for clock in CLOCKS}
    by_law = {law: {clock: describe([row for row in rows if row['clock'] == clock and row['law'] == law])
                    for clock in CLOCKS} for law in sorted({row['law'] for row in rows})}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'protected-transfer-clock-diagnostics.csv', rows)
    write_json(output / 'protected-transfer-clock-diagnostics.json', dict(by_clock=by_clock, by_law=by_law))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report(Path(__file__).resolve().parent, args.output)
