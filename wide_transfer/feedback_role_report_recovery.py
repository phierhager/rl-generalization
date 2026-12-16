"""Rebuild the cue-role report by family using the original qualification archives."""

import argparse
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import feedback_role_panel as design
from wide_transfer.feedback_role_evaluation import verdict
from wide_transfer.feedback_role_study import family_report, matrix


def summarize(family, source, output):
    paths = sorted(source.rglob('*.jsonl.gz'))
    planned = {f'{family}-{item["shard"]}.jsonl.gz': item['shard']
               for item in matrix(design)['include'] if item['family'] == family}
    if len(paths) != len(planned) or {path.name for path in paths} != set(planned):
        raise ValueError('the recovery requires every original shard from the selected family')
    cells, receipts = family_report(design.__name__, family, [(path, planned[path.name]) for path in paths])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(source, output):
    paths = sorted(source.rglob('*.json'))
    by_family = {path.stem: path for path in paths}
    if len(paths) != len(by_family) or set(by_family) != set(design.FAMILIES):
        raise ValueError('the recovery requires exactly one verified fragment per registered family')
    cells, receipts = [], []
    for family in design.FAMILIES:
        fragment = read_json(by_family[family])
        expected = {(family, index) for index in range(design.SHARDS[family])}
        found = {(receipt['family'], receipt['shard']) for receipt in fragment['receipts']}
        if (len(found) != len(fragment['receipts']) or found != expected
                or any(cell['family'] != family for cell in fragment['cells'])):
            raise ValueError('a recovered fragment changed its original family')
        cells.extend(fragment['cells'])
        receipts.extend(fragment['receipts'])
    expected_count = len(design.DRAWS) * sum(len(design.regimes(family)) for family in design.FAMILIES)
    if sum(receipt['rows'] for receipt in receipts) != expected_count:
        raise ValueError('the recovery omitted original qualification cases')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=design.FAMILIES)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.family is None:
        assemble(args.source, args.output)
    else:
        summarize(args.family, args.source, args.output)
