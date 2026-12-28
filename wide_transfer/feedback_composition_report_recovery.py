"""Rebuild the signed assessment using independent family workers."""
import argparse
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import feedback_composition_panel as panel
from wide_transfer.feedback_composition_evaluation import verdict
from wide_transfer.feedback_composition_study import matrix, roster, validate
from wide_transfer.monitored_stage_counts import verified_shard


def summarize_family(family, filenames, engineering):
    seal = panel.lock()
    cells = {law: [] for law in panel.regimes(family)}
    receipts = []
    for filename in filenames:
        path = Path(filename)
        shard = int(path.name.removesuffix('.jsonl.gz').rsplit('-', 1)[1])
        receipt, rows = verified_shard(path, seal)
        expected = set(roster(panel, family, shard, engineering))
        receipts.append(dict(family=family, shard=shard, **receipt))
        for row in rows:
            identity = (row['family'], row['regime'], row['draw'])
            expected.remove(identity)
            validate(panel.PANEL, row, identity)
            for record in row['arms'].values():
                repair = record.get('repair')
                if repair is None:
                    continue
                feedback = repair['feedback']
                if feedback is not None:
                    repair['feedback'] = dict(corrections=feedback['corrections'])
                event = repair['event_evidence']
                if event is not None:
                    if 'log' in event:
                        event['log'] = range(len(event['log']))
                    if 'paths' in event:
                        del event['paths']
            cells[identity[1]].append(row)
        if expected:
            raise ValueError(f'original shard {filename} omitted registered draws')
    return ([cell for law, rows in cells.items()
             for cell in panel.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))],
            receipts)


def family_report(family, source, output):
    if family not in panel.FAMILIES:
        raise ValueError('choose a registered family')
    expected = {f"{family}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include'] if job['family'] == family}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('the selected family needs all its original shards')
    cells, receipts = summarize_family(family, paths, False)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(source, output):
    observed = sorted(source.rglob('*.json'))
    files = {path.stem: path for path in observed}
    if len(files) != len(observed) or set(files) != set(panel.FAMILIES):
        raise ValueError('the report requires one original fragment per family')
    cells, receipts = [], []
    for family in panel.FAMILIES:
        fragment = read_json(files[family])
        roster_ids = {(row['family'], row['shard']) for row in fragment['receipts']}
        if (len(roster_ids) != len(fragment['receipts']) or roster_ids != {(family, n) for n in range(panel.SHARDS[family])}
                or any(item['family'] != family for item in fragment['cells'])):
            raise ValueError('a report fragment changed its registered family')
        cells.extend(fragment['cells'])
        receipts.extend(fragment['receipts'])
    if sum(row['rows'] for row in receipts) != 47104:
        raise ValueError('the report must cover every registered case')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.family is None:
        assemble(args.source, args.output)
    else:
        family_report(args.family, args.source, args.output)
