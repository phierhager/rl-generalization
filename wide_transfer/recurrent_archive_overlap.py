"""Compare archived proposals with approved repairs in verified service ledgers."""

import argparse
from collections import Counter
from csv import DictReader
import gzip
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv
from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer import recurrent_randomized_service_development as study
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_randomized_service_timing import CUSTODY


def compare(row, commands, fallback):
    ledger = row['arms']['randomized_history']
    switch = row['switch']
    incumbent = live_at(ledger['timeline'], switch-1)
    if incumbent is None:
        return []
    alarm = next((event['time'] for event in ledger['alarms'] if event['time'] >= switch), None)
    if alarm is None or live_at(ledger['timeline'], alarm-1) != incumbent:
        return ['pre_edit_incumbent']
    counts = ['pre_edit_incumbent', 'withdrew_incumbent']
    repair = next((attempt for attempt in ledger['receipt']['attempts']
                   if attempt['approved'] and attempt['start'] >= alarm), None)
    if repair is None:
        return counts
    counts.append('approved_repair')
    earlier = tuples(incumbent[1])
    approved = tuples(repair['rules'])
    proposals = archive.variants(earlier, commands, fallback)
    if approved == earlier:
        counts.append('same_rule_list')
    elif approved in proposals:
        counts.append('transformed_rule_list')
    target_keys = {key for key, _ in approved}
    if any({key for key, _ in rules} == target_keys for rules in proposals):
        counts.append('represented_key_set')
    return counts


def report(source, output, custody):
    with custody.open(newline='', encoding='utf-8') as receipts:
        hashes = {row['name']: row['payload_sha256'] for row in DictReader(receipts)}
    records = []
    edits = tuple(law for law in REGIMES if law != 'stationary')
    for family, law in product(study.PANELS, edits):
        name = f'{family}-{law}'
        path = source/f'{name}.jsonl.gz'
        if file_hash(path) != hashes[f'recurrent-randomized-service-source-{name}']:
            raise ValueError(f'signed source changed for {name}')
        panel = study.PANELS[family]
        commands = panel.capability(panel.TASKS[family]).allowed_commands
        counts = Counter()
        with gzip.open(path, 'rt', encoding='utf-8') as ledger:
            for draw, line in zip(study.DRAWS, ledger, strict=True):
                row = json.loads(line)
                if (row['family'], row['regime'], row['draw']) != (family, law, draw):
                    raise ValueError(f'registered draw order changed for {name}')
                counts.update(compare(row, commands, panel.FALLBACK))
        records.append(dict(family=family, law=law, draws=len(study.DRAWS), **{key: counts[key] for key in (
            'pre_edit_incumbent', 'withdrew_incumbent', 'approved_repair', 'same_rule_list',
            'transformed_rule_list', 'represented_key_set')}))
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--custody', type=Path, default=CUSTODY)
    args = parser.parse_args()
    report(args.source, args.output, args.custody)
