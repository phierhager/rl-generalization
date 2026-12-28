"""Reassemble signed randomized-service outputs after independent ledger verification."""

import argparse
import gzip
import json
from csv import DictReader
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import recurrent_randomized_service_development as study
from wide_transfer.verify import ROOT


PREFIX = 'recurrent-randomized-service-'
SIGNED = ROOT/'wide_transfer'/f'{PREFIX}signed-source-receipts.csv'


def report(source, output):
    lock = study.seal()
    with SIGNED.open(newline='', encoding='utf-8') as receipts:
        known = {row['name']: row for row in DictReader(receipts)}

    def verified(path, family, law):
        name = f'{PREFIX}source-{family}-{law}'
        metadata = read_json(path.with_suffix('.json'))
        sha = file_hash(path)
        signed = known[name]
        if (metadata != dict(lock=lock, sha256=sha, rows=len(study.DRAWS)) or sha != signed['payload_sha256']
                or int(signed['rows']) != len(study.DRAWS)):
            raise ValueError(f'the downloaded ledger differs from the independently verified source for {name}')
        with gzip.open(path, 'rt', encoding='utf-8') as records:
            for draw, line in zip(study.DRAWS, records, strict=True):
                row = json.loads(line)
                if (row['family'], row['regime'], row['draw']) != (family, law, draw):
                    raise ValueError('the verified ledger must preserve every draw in its registered order')
                yield row

    with patch.object(study, 'read_source', verified):
        study.aggregate(source, output)
    for name in ('cells.csv', 'chronology.csv', 'verdict.json'):
        published = ROOT/'wide_transfer'/f'{PREFIX}{name}'
        if file_hash(output/name) != file_hash(published):
            raise ValueError(f'the recovered {name} differs from the independently published result')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.output)
