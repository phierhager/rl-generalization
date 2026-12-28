"""Reconstruct contributions from carried and freshly approved controllers."""

import argparse
from collections import Counter
from csv import DictReader
import gzip
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv


DESIGNS = ('adaptive_evidence_transfer_external', 'pair_credit_transfer_external')
PHASES = 'early', 'sampled', 'final'
STAGES = 'fallback', 'fresh_approval', 'crossing_approval', 'carried_checked', 'carried_unchecked'


def stages(row, trace, floor, phase):
    score = trace['scores'][phase]
    if not score['active']:
        return 'fallback'
    clock, change = row['clocks'][phase], row['switch']
    accepted = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock]
    if not accepted:
        raise ValueError('active policies require an existing approval at the assessment clock')
    admission = max(accepted, key=lambda trial: trial['finish'])
    if admission['start'] >= change:
        return 'fresh_approval'
    if admission['finish'] >= change:
        return 'crossing_approval'
    checked = any(change <= start <= finish <= clock and verified and payout >= floor
                  for start, finish, _, _, payout, _, verified in trace['sequence_renewals'])
    return 'carried_checked' if checked else 'carried_unchecked'


def verified_rows(design, directory):
    registration = design.lock()
    receipt = read_json(directory / 'verification.json')
    with (directory / 'signed-sources.csv').open(encoding='utf-8', newline='') as file:
        sources = list(DictReader(file))
    expected = {(item['task'], item['law'], item['shard']) for item in design.matrix()}
    actual = {(item['task'], item['law'], int(item['shard'])) for item in sources}
    if (receipt['registration'] != registration or receipt['byte_exact'] != receipt['histories']
            or len(expected) != len(sources) or len(sources) != receipt['shards'] or actual != expected
            or sum(int(entry['draws']) for entry in sources) != receipt['matched_draws']):
        raise ValueError('require the complete independently verified hosted study')
    for entry in sources:
        task, law, shard = entry['task'], entry['law'], int(entry['shard'])
        source = directory / 'source' / f'{task}-{law}-{shard}.jsonl.gz'
        roster = design.roster(task, law, shard)
        if entry['lock'] != registration or file_hash(source) != entry['sha256'] or len(roster) != int(entry['draws']):
            raise ValueError('source hashes must match previously authenticated receipts')
        with gzip.open(source, 'rb') as file:
            for identity, line in zip(roster, file, strict=True):
                row = json.loads(line)
                if (row['family'], row['law'], row['draw']) != identity or set(row['arms']) != set(design.study.ARMS):
                    raise ValueError('require the original paired roster')
                if task != design.REFUSAL:
                    yield row


def summarize(design, directory):
    totals, gains, counts = Counter(), Counter(), Counter()
    for row in verified_rows(design, directory):
        family, law = row['family'], row['law']
        floor = design.FAMILIES[family].baseline
        for arm, trace in row['arms'].items():
            for phase in PHASES:
                key = family, law, arm, phase
                stage = stages(row, trace, floor, phase)
                counts[key, stage] += 1
                gains[key, stage] += trace['scores'][phase]['gain']
                totals[key] += 1
    with (directory / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as file:
        archived = {(row['family'], row['law'], row['arm']): row for row in DictReader(file)
                    if row['family'] != design.REFUSAL}
    for (family, law, arm, phase), total in sorted(totals.items()):
        cell = archived[family, law, arm]
        key = family, law, arm, phase
        fractions = {stage: gains[key, stage] / total for stage in STAGES}
        active = total - counts[key, 'fallback']
        if (total != int(cell['draws']) or active != int(cell[f'{phase}_active'])
                or abs(sum(fractions.values()) - float(cell[f'{phase}_gain'])) > 1e-12):
            raise ValueError('approval contributions must reconstruct the complete hosted gain and availability')
        yield dict(family=family, law=law, arm=arm, phase=phase, draws=total, gain=sum(fractions.values()),
                   **{f'{stage}_draws': counts[key, stage] for stage in STAGES},
                   **{f'{stage}_gain': fractions[stage] for stage in STAGES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', choices=DESIGNS, required=True)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(f'wide_transfer.{args.design}')
    write_csv(args.output, list(summarize(design, args.verified_report)))
