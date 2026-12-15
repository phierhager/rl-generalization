"""Measure the fit allowance left by observed repair starts and entry audits."""

import argparse
from collections import defaultdict
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import median

from confirmatory.study import read_json, write_csv
from wide_transfer import return_probe_structure_external as registered
from wide_transfer import return_probe_structure_portfolio as method


DIAGNOSIS = next(family for family, law in registered.NOMINATIONS.items() if law == 'observation')
ARMS = method.STRUCTURE, method.PRIMARY
LAWS = 'objective', 'observation', 'actions'
ASSIGNMENT = .95


def first_approved(deployment, change):
    successful = [trial for trial in deployment['trials'] if trial['start'] >= change and trial['approval']
                  and trial['route'] == method.replies.TAG]
    return min(successful, key=lambda trial: trial['finish'], default=None)


def remaining(rows, required_fraction):
    required = ceil(len(rows)*required_fraction/ASSIGNMENT)
    budgets = sorted((row['allowance'] for row in rows if row is not None), reverse=True)
    return budgets[required-1] if len(budgets) >= required else None


def summary(directory):
    confirmation = read_json(directory/'verification.json')
    if confirmation['registration'] != registered.lock() or confirmation['byte_exact'] != confirmation['histories']:
        raise ValueError('require the verified registered transfer report and its signed sources')
    observations = defaultdict(dict)
    for law in LAWS:
        for source in sorted((directory/'source').glob(f'{DIAGNOSIS}-{law}-*.jsonl.gz')):
            with gzip.open(source, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    for arm in ARMS:
                        outcome = first_approved(row['arms'][arm], row['switch'])
                        found = None
                        if outcome is not None:
                            start, fit, audit, finish = (outcome[name] for name in ('start', 'fit_charge', 'audit_charge', 'finish'))
                            if start+fit+audit != finish:
                                raise ValueError('the charged repair must close at the recorded clock')
                            cutoff = row['clocks']['early']
                            found = dict(delay=start-row['switch'], fit=fit, audit=audit, early=finish <= cutoff,
                                         complete=finish-row['switch'], allowance=cutoff-start-audit)
                        key = observations[law, arm]
                        if row['draw'] in key:
                            raise ValueError('duplicate registered repair draw')
                        key[row['draw']] = found
    if set(observations) != {(law, arm) for law in LAWS for arm in ARMS}:
        raise ValueError('the registered reply repair cells are incomplete')
    for (law, arm), group in sorted(observations.items()):
        if set(group) != set(registered.study.DRAWS):
            raise ValueError('each row must cover the entire frozen draw cohort')
        found = [row for row in group.values() if row is not None]
        timings = {f'median_{key}': median(row[key] for row in found) for key in ('delay', 'fit', 'audit', 'complete')}
        yield dict(law=law, arm=arm, draws=len(group), first_approved=len(found), **timings,
                   finish_by_early=sum(row['early'] for row in found),
                   eligible_with_zero_fit=sum(row['allowance'] >= 0 for row in found),
                   max_fit_charge_for_point_80=remaining(group.values(), .80),
                   max_fit_charge_for_point_90=remaining(group.values(), .90))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(summary(args.verified)))
