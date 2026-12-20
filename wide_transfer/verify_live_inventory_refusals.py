"""Recount zero-spend refusals without changing the sealed inventory report."""

import argparse
from csv import DictReader
import gzip
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import live_inventory_scope_transfer_external as design


def audit(directory):
    with (directory / 'signed-sources.csv').open(encoding='utf-8', newline='') as file:
        sources = [row for row in DictReader(file) if row['task'] == design.REFUSAL]
    with (directory / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as file:
        official = {(row['law'], row['arm']): row for row in DictReader(file)
                    if row['family'] == design.REFUSAL}
    lock = design.lock()
    if read_json(directory / 'verification.json')['registration'] != lock:
        raise ValueError('the receipt must identify the sealed inventory study')
    roster = {(law, shard) for law in design.regimes(design.REFUSAL) for shard in range(design.study.SHARDS)}
    if len(sources) != len(roster) or {(row['law'], int(row['shard'])) for row in sources} != roster:
        raise ValueError('require every authenticated refusal shard')

    records = {law: [] for law in design.regimes(design.REFUSAL)}
    for source in sources:
        law, shard = source['law'], int(source['shard'])
        path = directory / 'source' / f'{design.REFUSAL}-{law}-{shard}.jsonl.gz'
        identities = design.roster(design.REFUSAL, law, shard)
        if source['lock'] != lock or source['sha256'] != file_hash(path) or int(source['draws']) != len(identities):
            raise ValueError('refusal evidence must match its authenticated source receipt')
        with gzip.open(path, 'rb') as file:
            for identity, line in zip(identities, file, strict=True):
                row = json.loads(line)
                if (row['family'], row['law'], row['draw']) != identity or set(row['arms']) != set(design.study.ARMS):
                    raise ValueError('refusal evidence must match the original paired roster')
                records[law].append(row)

    for law, rows in sorted(records.items()):
        audited = []
        for row in rows:
            arms = {}
            for arm, trace in row['arms'].items():
                normalized = trace.copy()
                if 'inventory_offers' in normalized and normalized['inventory_offers'] == []:
                    del normalized['inventory_offers']
                arms[arm] = normalized
            audited.append(dict(row, arms=arms))
        for arm in design.study.ARMS:
            sealed = design.study.cell(design, rows, arm)
            archived = official[law, arm]
            if any(str(sealed[name]) != archived[name] for name in ('draws', 'refused', 'refusal_upper')):
                raise ValueError('the original scorer must reproduce the hosted refusal result')
            normalized = design.study.cell(design, audited, arm)
            yield dict(law=law, arm=arm, draws=normalized['draws'], signed_refused=sealed['refused'],
                       signed_failure_upper=sealed['refusal_upper'], audited_refused=normalized['refused'],
                       audited_failure_upper=normalized['refusal_upper'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(audit(args.verified_report)))
