"""Attribute early availability to the stages of signed external observation repairs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import observation_binding_transfer_external as design


STAGES = 'wait', 'fitting', 'audit'


def measure(verified, panel=design):
    cells = defaultdict(list)
    for row in freshness.verified_rows(panel, verified):
        if row['law'] != 'observation':
            continue
        switch, early = row['switch'], row['clocks']['early']
        for arm, trace in row['arms'].items():
            score = trace['scores']['early']
            attempts = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= switch]
            first = min(attempts, key=lambda trial: trial['finish'], default=None)
            item = dict(active=score['active'], gain=score['gain'], fresh=first is not None,
                        early_fresh=bool(first and first['finish'] <= early))
            if first:
                timing = dict(wait=first['start']-switch, fitting=first['fit_charge'], audit=first['audit_charge'])
                if any(value < 0 for value in timing.values()) or sum(timing.values()) > first['finish'] - switch:
                    raise ValueError('charged stages must fit in the observed wait for approval')
                item.update(timing)
                item.update({f'early_without_{stage}': first['finish'] - charge <= early for stage, charge in timing.items()})
                item['early_without_wait_or_fitting'] = first['finish'] - timing['wait'] - timing['fitting'] <= early
            cells[row['family'], arm].append(item)
    for (family, arm), records in sorted(cells.items()):
        active = [row for row in records if row['active']]
        fresh = [row for row in records if row['fresh']]
        if any(row['gain'] != 0. for row in records if not row['active']):
            raise ValueError('an inactive history must score the reference gain of zero')
        timing = {f'median_{stage}': median(row[stage] for row in fresh) if fresh else None for stage in STAGES}
        scenarios = {f'early_without_{stage}': sum(row.get(f'early_without_{stage}', False) for row in records)
                     for stage in (*STAGES, 'wait_or_fitting')}
        yield dict(family=family, arm=arm, draws=len(records), early_active=len(active), eventually_fresh=len(fresh),
                   early_availability_ceiling=len(active)/len(records), early_gain=mean(row['gain'] for row in records),
                   gain_share_when_active=mean(row['gain'] for row in active) if active else None,
                   early_fresh=sum(row['early_fresh'] for row in records), **timing, **scenarios)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(measure(args.verified_report)))
