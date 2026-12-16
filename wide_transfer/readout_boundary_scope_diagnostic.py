"""Audit discovery, composition, and repair on prespecified boundary shards."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import readout_boundary_panel as panel
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.panel import REGIMES
from wide_transfer.readout_boundary_study import ARMS
from wide_transfer.readout_boundary_tasks import QUERY


SHARDS = 0, 31, 63
READOUT_TAGS = frozenset((readout.TAG, adaptive.TAG, repeated.TAG))


def record(row, arm):
    receipt = row['arms'][arm]['receipt']
    first = receipt['attempts'][0]
    fit, proposed = first['fitted'], first['rules']
    queried = {role[0] for role in fit.get('readout_roles', ()) if QUERY <= role[0] < QUERY+4}
    cutoff = row['clocks'][-1]
    current = live_at(receipt['timeline'], cutoff)
    tag = proposed[0][0][0] if proposed else None
    return dict(query_contexts=len(queried), surveyed_readout=bool(fit.get('readout_roles')),
                usable_readout=bool(fit.get('readout_validated')), acquisition_retried=bool(fit.get('acquisition_retry')),
                proposed_readout=tag in READOUT_TAGS, approved=first['approved'],
                released_readout=first['approved'] and tag in READOUT_TAGS,
                accumulated=bool(fit.get('repeated_fit_sha256')), summaries_changed=fit.get('repeated_summary_changes', 0),
                active=bool(current), final_readout=bool(current) and current[0][0][0] in READOUT_TAGS,
                final_accumulated=bool(current) and current[0][0][0] == repeated.TAG,
                first_fit_charge=first['audit']['start']-first['start'])


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = {(row['family'], int(row['shard'])): row for row in DictReader(stream) if row['engineering'] == 'False'}
    groups = defaultdict(dict)
    lock = panel.lock()
    for family in panel.NOMINATIONS:
        for shard in SHARDS:
            for row in source_rows(archives, sources[family, shard], shard, lock, registration=panel, family=family):
                if row['regime'] in REGIMES:
                    for arm in ARMS:
                        groups[family, row['regime'], arm][row['draw']] = record(row, arm)
    if len(groups) != len(panel.NOMINATIONS)*len(REGIMES)*len(ARMS) or any(len(trials) != 48 for trials in groups.values()):
        raise ValueError('the stage diagnosis requires every prespecified raw draw')
    entries = []
    for (family, law, arm), rows in sorted(groups.items()):
        records = tuple(rows.values())
        counts = Counter(item['query_contexts'] for item in records)
        totals = {name: sum(sample[name] for sample in records) for name in records[0]
                  if name not in ('query_contexts', 'first_fit_charge')}
        entries.append(dict(family=family, law=law, arm=arm, draws=len(records), **totals,
                            first_fit_mean_charge=mean(row['first_fit_charge'] for row in records),
                            **{f'query_contexts_{count}': counts[count] for count in range(5)}))
    write_csv(output, entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archives', 'receipts', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    report(**vars(parser.parse_args()))
