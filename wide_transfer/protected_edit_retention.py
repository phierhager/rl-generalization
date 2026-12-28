"""Pair registered stationary and edited outcomes within each assessed family."""

import argparse
from csv import DictReader
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


EDITS = 'actions', 'observation', 'dynamics', 'objective'
TARGETS = 80, 90


def summarize(rows):
    items = {(row['family'], row['regime']): row for row in rows}
    families = sorted({row['family'] for row in rows})
    if len(items) != len(rows) or set(items) != set(product(families, ('stationary', *EDITS))):
        raise ValueError('provide the five first-assessment conditions for every family')
    for family in families:
        if len({(items[family, law]['panel'], items[family, law]['primary_arm'])
                for law in ('stationary', *EDITS)}) != 1:
            raise ValueError('matched family conditions require the same study and learner')

    for target, law in product(TARGETS, EDITS):
        joint = f'joint_{target}'
        passed = [items[family, law] for family in families if items[family, 'stationary'][joint] == 'True']
        missed = [row for row in passed if row[joint] != 'True']
        gain_columns = f'sampled_oracle_{target}', f'final_oracle_{target}'
        risk_columns = 'sampled_risk_pass', 'final_risk_pass'
        yield dict(gain_threshold=target, edit=law, families=len(families), stationary_joint=len(passed),
                   retained_joint=len(passed) - len(missed),
                   new_joint=sum(items[family, law][joint] == 'True' and items[family, 'stationary'][joint] == 'False'
                                 for family in families),
                   lost_joint=len(missed),
                   lost_only_gain=sum(all(row[key] == 'True' for key in risk_columns)
                                      and any(row[key] != 'True' for key in gain_columns) for row in missed),
                   missed_final_gain=sum(row[gain_columns[1]] != 'True' for row in missed),
                   established_final_shortfall=sum(row[f'final_oracle_{target}_shortfall'] == 'True' for row in missed),
                   final_only_joint=sum(row[gain_columns[1]] == row[risk_columns[1]] == 'True' for row in missed))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('ledger', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with args.ledger.open(encoding='utf-8', newline='') as stream:
        write_csv(args.output, list(summarize(list(DictReader(stream)))))
