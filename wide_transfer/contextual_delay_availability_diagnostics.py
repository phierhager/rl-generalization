"""Attribute the verified contextual-delay gain deficits to availability and fit quality."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_transfer_external as design
from wide_transfer.panel import REGIMES


def checkpoints(histories, phase):
    values = [history['scores'][phase] for _, history in histories]
    live = [item for item in values if item['active']]
    return {f'{phase}_active': len(live), f'{phase}_gain': mean(item['gain'] for item in values),
            f'{phase}_active_gain': mean(item['gain'] for item in live) if live else None,
            f'{phase}_availability_ceiling': sum(item['share'] for item in live) / len(values)}


def recertifications(histories):
    repairs = []
    for row, history in histories:
        changed, early, final = row['switch'], row['clocks']['early'], row['clocks']['final']
        qualified = [trial for trial in history['trials'] if trial['approval'] and
                     changed <= trial['start'] <= trial['finish'] <= final]
        if not qualified:
            continue
        decision = min(qualified, key=lambda item: item['finish'])
        finish, fit, audit = (decision[name] for name in ('finish', 'fit_charge', 'audit_charge'))
        repairs.append((finish - changed, fit, audit, finish <= early, finish - fit <= early,
                        finish - audit <= early, finish - fit - audit <= early))
    report = {'post_edit_repairs': len(repairs)}
    for i, name in enumerate(('finish', 'fit_charge', 'audit_charge')):
        report[f'median_repair_{name}'] = median(row[i] for row in repairs) if repairs else None
    for i, name in enumerate(('observed', 'remove_fit', 'remove_audit', 'remove_both'), start=3):
        report[f'early_repair_{name}'] = sum(row[i] for row in repairs)
    return report


def analyze(source):
    groups, seen = defaultdict(list), set()
    for shard in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(shard, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                family, law, draw = (row[name] for name in ('family', 'law', 'draw'))
                if family not in design.NOMINATIONS or law not in REGIMES:
                    continue
                if (family, law, draw) in seen or draw not in design.study.DRAWS:
                    raise ValueError('the diagnostic requires one copy of each registered history')
                seen.add((family, law, draw))
                for arm, history in row['arms'].items():
                    groups[family, law, arm].append((row, history))
    expected = len(design.NOMINATIONS) * len(REGIMES) * len(design.study.ARMS)
    if len(groups) != expected or any(len(group) != len(design.study.DRAWS) for group in groups.values()):
        raise ValueError('use all four registered arms and ordinary conditions')
    for (family, law, arm), group in sorted(groups.items()):
        yield dict(family=family, law=law, arm=arm, draws=len(group),
                   **checkpoints(group, 'early'), **checkpoints(group, 'final'), **recertifications(group))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(analyze(args.source)))
