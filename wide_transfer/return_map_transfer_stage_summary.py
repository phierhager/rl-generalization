"""Separate activity, fitting, nomination and admission on verified holdout histories."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import return_map_transfer_external as design
from wide_transfer import return_map_transfer_portfolio as study


def summarize(root):
    verified = read_json(root / 'verification.json')
    if (verified['registration'] != design.lock() or verified['byte_exact'] != verified['histories']
            or verified['matched_draws'] != len(design.matrix(1)) * len(design.study.DRAWS)):
        raise ValueError('require the complete independently verified report before counting discovery stages')
    with (root / 'signed-sources.csv').open(encoding='utf-8', newline='') as stream:
        signed = {f"{row['task']}-{row['law']}-{row['shard']}.jsonl.gz": row['sha256'] for row in csv.DictReader(stream)}
    sources = sorted((root / 'source').glob('*.jsonl.gz'))
    if len(sources) != verified['shards'] or {file.name for file in sources} != set(signed):
        raise ValueError('require the complete signed source inventory')
    groups, sizes, rejections = defaultdict(Counter), Counter(), defaultdict(Counter)
    for file in sources:
        if file_hash(file) != signed[file.name]:
            raise ValueError(f'the verified shard changed: {file.name}')
        with gzip.open(file, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['family'] not in design.NOMINATIONS:
                    continue
                for arm in design.study.ARMS:
                    key = row['family'], row['law'], arm
                    history = row['arms'][arm]
                    evidence = history['return_map_evidence']
                    trials = history['trials']
                    sizes[key] += 1
                    counts = groups[key]
                    counts['opened'] += bool(evidence['activity_gates'])
                    counts['paid_map_fit'] += bool(evidence['map_trials'])
                    counts['map_resets'] += evidence['map_trials']
                    counts['map_nominated'] += any(trial['public_history_status'] == 'return_map_candidate' for trial in trials)
                    counts['map_approved'] += any(trial['approval'] and trial['route'] == study.learner.TAG for trial in trials)
                    counts['constant_nominated'] += any(trial['public_history_status'] == 'constant_candidate' for trial in trials)
                    counts['constant_approved'] += any(trial['approval'] and trial['route'] == study.learner.simple.TAG for trial in trials)
                    counts['any_approved'] += any(trial['approval'] for trial in trials)
                    counts['final_active'] += history['scores']['final']['active']
                    rejections[key].update(trial['status'] for trial in trials if not trial['approval']
                                           and trial['public_history_status'] in ('return_map_candidate', 'constant_candidate'))
    expected = {(family, law, arm) for family in design.NOMINATIONS
                for law in design.regimes(family) for arm in design.study.ARMS}
    if set(groups) != expected or set(sizes.values()) != {len(design.study.DRAWS)}:
        raise ValueError('need every registered ordinary and adverse condition')
    for (family, law, arm), counts in sorted(groups.items()):
        key = family, law, arm
        yield dict(family=family, law=law, arm=arm, draws=sizes[key], **counts,
                   nominated_rejections=json.dumps(rejections[key], sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(summarize(args.verified)))
