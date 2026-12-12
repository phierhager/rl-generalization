"""Trace the quote groups used by live controllers in the signed supplier cohort."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path

from confirmatory.study import file_hash, write_csv
from online_study.__main__ import read_records
from wide_transfer import combined_external_panel as panel
from wide_transfer.combined_external_evaluation import ARMS, PHASES
from wide_transfer.combined_external_tasks import JointSupplierOffers
from wide_transfer.panel import REGIMES
from wide_transfer.persistent_event_feedback import TAG
from wide_transfer.protected_prefix_study import roster


FAMILY = panel.MEMORY_FAMILY
REQUESTS = range(JointSupplierOffers.REQUEST, JointSupplierOffers.REQUEST + 3)
OBSERVATION_EDIT_OFFSET = 10


def groups_of_rules(rules):
    if not rules or rules[0][0][0] != TAG:
        return (), 0
    distinct = {key[1] for key, _ in rules[1:] if key[1] in REQUESTS}
    return rules[0][0][1], len(distinct)


def retained_count(groups):
    buckets = [set(group) for group in groups]
    retained = set()
    for base in JointSupplierOffers.OFFER:
        edited = base + OBSERVATION_EDIT_OFFSET
        support = next((index for index, group in enumerate(buckets)
                        if {base, base+1} <= group or {edited, edited+1} <= group), None)
        if support is not None:
            retained.add(support)
    return len(retained)


def tally(row, counts):
    for arm in ARMS:
        ledger = row['arms'][arm]
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            attempts = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock]
            fit = attempts[0]['fitted'] if attempts else {}
            fitted_count = retained_count(fit.get('groups') or fit.get('event_groups', ()))
            active = ledger['scores'][phase]['active']
            approved = [attempt for attempt in attempts if attempt['approved']]
            rules, num_readings = groups_of_rules(approved[-1]['rules'] if active else None)
            features = retained_count(rules)
            key = row['regime'], arm, phase
            counts[key].update(dict(draws=1, passive_routing='retained_branch' in fit,
                                    recurrent_route=bool(fit.get('retained_branch')),
                                    acquisition_attempt=int('anchor_charge' in fit),
                                    acquisition_retry=sum(bool(a['fitted'].get('acquisition_retry')) for a in attempts),
                                    first_fit_quotes=fitted_count, first_fit_both_quotes=fitted_count == 2,
                                    live_retained_one=features == 1, live_retained_both=features == 2,
                                    live_request_readings=num_readings if features else 0,
                                    live_both_all_requests=features == 2 and num_readings == len(REQUESTS)))
            if features == 2:
                counts[key]['live_both_offered_gain'] += ledger['scores'][phase]['offered_value'] - row['baseline']['value']


def report(source, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        proofs = sorted((row for row in DictReader(stream) if row['family'] == FAMILY and row['engineering'] == 'False'),
                        key=lambda row: int(row['shard']))
    if [int(row['shard']) for row in proofs] != list(range(panel.SHARDS[FAMILY])):
        raise ValueError('provide all original supplier source receipts once')
    seal = panel.lock()
    counts = defaultdict(Counter)
    for shard, proof in enumerate(proofs):
        path = source / f'{FAMILY}-{shard}.jsonl.gz'
        identities = tuple(roster(panel, FAMILY, shard))
        if proof['lock'] != seal or file_hash(path) != proof['sha256'] or int(proof['rows']) != len(identities):
            raise ValueError(f'the registered supplier source differs for shard {shard}')
        for identity, row in zip(identities, read_records(path), strict=True):
            if identity != (row['family'], row['regime'], row['draw']):
                raise ValueError(f'the original row order differs for shard {shard}')
            if row['regime'] in REGIMES:
                tally(row, counts)
    if len(counts) != len(REGIMES)*len(ARMS)*len(PHASES) or {c['draws'] for c in counts.values()} != {len(panel.DRAWS)}:
        raise ValueError('the supplier evidence roster is incomplete')
    rows = [dict(law=law, arm=arm, phase=phase, **group) for (law, arm, phase), group in sorted(counts.items())]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--source', '--receipts', '--output'):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    report(args.source, args.receipts, args.output)
