"""Rebuild the native report from the original sealed qualification artifacts."""

import argparse
from csv import DictReader
from pathlib import Path

from confirmatory.study import read_json, write_json
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair_study import assemble, compact, roster, validate
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.verify import ROOT


FAMILY = 'native_piece_redeployment'
BATCHES = 4
SIGNED = ROOT / 'wide_transfer' / 'allocated-repair-panel-signed-source-receipts.csv'


def original(source):
    count = design.SHARDS[FAMILY]
    names = {f'{FAMILY}-{index}.jsonl.gz': index for index in range(count)}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != count or {path.name for path in paths} != set(names):
        raise ValueError('supply all original native qualification shards')
    with SIGNED.open(encoding='utf-8') as stream:
        receipts = {int(row['shard']): row for row in DictReader(stream) if row['family'] == FAMILY}
    if set(receipts) != set(names.values()):
        raise ValueError('the signed source receipts are incomplete')
    return [(path, names[path.name], receipts[names[path.name]]) for path in paths]


def original_rows(path, shard, signed, seal):
    receipt, stream = verified_shard(path, seal)
    if receipt['sha256'] != signed['payload_sha256'] or receipt['rows'] != int(signed['matched_cases']):
        raise ValueError(f'payload does not match its original GitHub archive receipt: {path.name}')
    rows = list(stream)
    expected = set(roster(design, FAMILY, shard))
    for row in rows:
        expected.remove((row['family'], row['regime'], row['draw']))
    if expected:
        raise ValueError(f'the original archive omitted registered outcomes: {path.name}')
    return dict(family=FAMILY, shard=shard, **receipt), rows


def replay(source, output, batch):
    seal = design.lock()
    records = []
    for path, shard, signed in original(source):
        if shard % BATCHES != batch:
            continue
        receipt, rows = original_rows(path, shard, signed, seal)
        for row in rows:
            validate(design.PANEL, row, (row['family'], row['regime'], row['draw']))
        records.append(receipt)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'batch-{batch}.json', records)


def family_report(source, proofs, output):
    seal = design.lock()
    expected = {f'batch-{index}.json' for index in range(BATCHES)}
    paths = sorted(proofs.rglob('*.json'))
    if len(paths) != BATCHES or {path.name for path in paths} != expected:
        raise ValueError('exactly one receipt is required from each protected replay batch')
    records = [row for path in paths for row in read_json(path)]
    signatures = {row['shard']: row for row in records}
    if len(records) != len(signatures) or set(signatures) != set(range(design.SHARDS[FAMILY])):
        raise ValueError('the report needs one replay receipt per original native shard')
    groups = {law: [] for law in design.regimes(FAMILY)}
    receipts = []
    for path, shard, signed in original(source):
        receipt, rows = original_rows(path, shard, signed, seal)
        if receipt != signatures[shard]:
            raise ValueError(f'original source changed after replay: {path.name}')
        receipts.append(receipt)
        for row in rows:
            compact(row)
            groups[row['regime']].append(row)
    cells = [cell for law, rows in groups.items()
             for cell in design.PANEL.aggregate(FAMILY, law, sorted(rows, key=lambda row: row['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{FAMILY}.json', dict(cells=cells, receipts=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay', 'family', 'assemble'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--proofs', type=Path)
    parser.add_argument('--batch', type=int, choices=range(BATCHES))
    settings = parser.parse_args()
    if settings.stage == 'replay' and settings.batch is not None:
        replay(settings.source, settings.output, settings.batch)
    elif settings.stage == 'family' and settings.proofs is not None:
        family_report(settings.source, settings.proofs, settings.output)
    elif settings.stage == 'assemble':
        assemble(design, settings.source, settings.output)
    else:
        parser.error('replay needs a batch index and family assembly needs all four batch receipts')


if __name__ == '__main__':
    main()
