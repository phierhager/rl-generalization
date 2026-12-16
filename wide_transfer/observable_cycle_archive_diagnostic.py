"""Compare admitted pre-edit and repaired waveforms in the signed absorber study."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from confirmatory.study import file_hash, write_csv
from wide_transfer import observable_cycle_study as study
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster


FAMILY = study.MEMORY_FAMILY
EDITS = tuple(law for law in REGIMES if law != 'stationary')


def source_rows(archives, source, shard, seal, *, registration=study, family=FAMILY):
    archive_path = archives / f"github-actions-artifact-{int(source['artifact'])}.zip"
    if archive_path.stat().st_size != int(source['bytes']) or file_hash(archive_path) != source['archive_sha256']:
        raise ValueError(f'the archived bytes have changed for shard {shard}')
    name = f'{family}-{shard}.jsonl'
    with ZipFile(archive_path) as archive:
        if sorted(archive.namelist()) != [name + '.gz', name + '.json']:
            raise ValueError(f'unexpected members in {family} shard {shard}')
        receipt = json.loads(archive.read(name + '.json'))
        payload = archive.read(name + '.gz')
    expected = dict(lock=seal, sha256=source['sha256'], rows=int(source['rows']))
    if receipt != expected or source['lock'] != seal or sha256(payload).hexdigest() != expected['sha256']:
        raise ValueError(f'the registered source digest has changed for shard {shard}')
    identities = tuple(roster(registration, family, shard))
    if len(identities) != expected['rows']:
        raise ValueError(f'the registered draw count has changed for shard {shard}')
    for identity, line in zip(identities, decompress(payload).splitlines(), strict=True):
        row = json.loads(line)
        if (row['family'], row['regime'], row['draw']) != identity:
            raise ValueError(f'the registered row order has changed for shard {shard}')
        yield row


def compare(row):
    ledger = row['arms']['cyclic_observed']['receipt']
    initial, repair = (entry for entry in ledger['attempts'] if entry['approved'])
    if not initial['finish'] < row['switch'] <= repair['start']:
        raise ValueError('the two admitted controllers must straddle the hidden edit')
    (initial_key, previous), = initial['rules']
    (repair_key, current), = repair['rules']
    tag = study.cycles.TAG
    if initial_key[0] != tag or repair_key[0] != tag or not initial_key[-1] or not repair_key[-1]:
        raise ValueError('the two controllers must both use observed phases')
    _, period, earlier, _ = initial_key
    _, new_period, later, _ = repair_key
    rotation = next((offset for offset in range(period) if previous[offset:] + previous[:offset] == current), None)
    old_labels, new_labels = dict(earlier), dict(later)
    return dict(rotation=rotation, same_period=period == new_period, same_phase_map=old_labels == new_labels,
                old_labels=len(old_labels), new_labels=len(new_labels), shared_labels=len(old_labels.keys() & new_labels.keys()))


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = [row for row in DictReader(stream) if row['family'] == FAMILY and row['engineering'] == 'False']
    ordered = sorted(sources, key=lambda row: int(row['shard']))
    if [int(row['shard']) for row in ordered] != list(range(study.SHARDS[FAMILY])):
        raise ValueError('provide each of the original absorber sources once')
    groups = defaultdict(list)
    seal = study.lock()
    for shard, source in enumerate(ordered):
        for row in source_rows(archives, source, shard, seal):
            if row['regime'] in EDITS:
                groups[row['regime']].append(compare(row))
    summary = []
    for law in EDITS:
        records = groups[law]
        if len(records) != len(study.DRAWS):
            raise ValueError(f'the retrospective cohort is incomplete for {law}')
        rotations = Counter(str(row['rotation']) for row in records if row['rotation'] is not None)
        summary.append(dict(law=law, draws=len(records), same_period=sum(row['same_period'] for row in records),
                            rotation_matches=rotations.total(), rotations=json.dumps(rotations, sort_keys=True),
                            unchanged_phase_map=sum(row['same_phase_map'] for row in records),
                            median_old_labels=median(row['old_labels'] for row in records),
                            median_current_labels=median(row['new_labels'] for row in records),
                            median_shared_labels=median(row['shared_labels'] for row in records)))
    write_csv(output, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--archives', '--receipts', '--output'):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
