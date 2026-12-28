"""Separate paired gain differences using verified archive-repair assessments."""

import argparse
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, write_csv
from wide_transfer import recurrent_archive_transforms_development as development
from wide_transfer.monitored_stage_counts import verified_shard


def contrast(row, control, phase):
    base = row['baseline']['value']
    width = row['ceiling'] - base
    archive = row['arms'][development.ARMS[-1]]['scores'][phase]
    reference = row['arms'][control]['scores'][phase]
    gain = (archive['offered_value'] - reference['offered_value']) / width
    archive_only = archive['active'] and not reference['active']
    control_only = reference['active'] and not archive['active']
    shared = archive['active'] and reference['active']
    assignment = value = 0.
    if shared:
        pa, pr = archive['operation'], reference['operation']
        qa = (archive['guarded']['value'] - base) / width
        qr = (reference['guarded']['value'] - base) / width
        assignment = (pa-pr) * (qa+qr) / 2
        value = (qa-qr) * (pa+pr) / 2
    available_archive = (archive['offered_value'] - base) / width if archive_only else 0.
    available_control = (base - reference['offered_value']) / width if control_only else 0.
    if not isclose(sum((available_archive, available_control, assignment, value)), gain, rel_tol=0., abs_tol=1e-12):
        raise ValueError('the signed offer difference must equal its availability, assignment and controller components')
    return dict(gain=gain, archive_only_gain=available_archive, control_only_gain=available_control,
                shared_operating_share_effect=assignment, shared_controller_effect=value,
                archive_only=archive_only, control_only=control_only, both_active=shared)


def summarize(rows, phases, controls):
    contrasts = defaultdict(list)
    for row in rows:
        family, law = row['family'], row['regime']
        for phase, control in product(phases, controls):
            contrasts[family, law, phase, control].append(contrast(row, control, phase))
    return [dict(family=family, law=law, phase=phase, control=control, draws=len(records),
                 **{field: mean(item[field] for item in records) for field in records[0]})
            for (family, law, phase, control), records in sorted(contrasts.items())]


def original_records(source, custody):
    hashes = {row['name']: row['payload_sha256'] for row in read_csv(custody)}
    signature = development.seal()
    for family, law in product(development.PANELS, development.LAWS):
        name = f'{family}-{law}'
        path = source / (name+'.jsonl.gz')
        receipt, records = verified_shard(path, signature)
        if hashes[f'recurrent-archive-transforms-source-{name}'] != receipt['sha256']:
            raise ValueError(f'the source no longer matches its original signed digest for {name}')
        panel = development.panel_for(family)
        for draw, row in zip(development.DRAWS, records, strict=True):
            development.validate(panel, row, (family, law, draw))
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--custody', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, summarize(original_records(args.source, args.custody), development.PHASES,
                                     development.ARMS[:-1]))
