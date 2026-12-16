"""Inspect retained state and realized gain in the prespecified noisy-report shards."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import readout_recovery_external_panel as panel
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.panel import REGIMES
from wide_transfer.readout_recovery_external_evaluation import ARMS, LATE
from wide_transfer.readout_role_repair import archived_roles


SHARDS = 0, 31, 63
NOISY = panel.MEMORY_FAMILY
DRAWS_PER_LAW = 48


def examine(row, arm, clock, phase):
    ledger = row['arms'][arm]
    score = ledger['scores'][phase]
    attempts = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock]
    approved = [attempt for attempt in attempts if attempt['approved']]
    live = approved[-1] if score['active'] else None
    tag = live['rules'][0][0][0] if live else None
    uses_readout = tag in (readout.TAG, adaptive.TAG)
    cues = {role.cue for program in archived_roles(live['rules']) for role in program} if uses_readout else set()
    floor = row['baseline']['value']
    width = row['ceiling']-floor
    return dict(active=bool(live), readout_active=uses_readout, measured_polarity=panel.NoisySampleIntegration.CALIBRATE in cues,
                measured_report=panel.NoisySampleIntegration.QUERY in cues,
                first_candidates=bool(attempts and attempts[0]['rules']),
                ever_approved=bool(approved), warm_active=bool(live and live['fitted'].get('warm_output')),
                new_active=bool(live and live['start'] >= row['switch']),
                offered=(score['offered_value']-floor)/width,
                raw_gain=(score['guarded']['value']-floor)/width if live else None)


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        index = {int(row['shard']): row for row in DictReader(stream)
                 if row['family'] == NOISY and row['engineering'] == 'False'}
    signature = panel.lock()
    groups = defaultdict(list)
    observed = defaultdict(set)
    for shard in SHARDS:
        for row in source_rows(archives, index[shard], shard, signature, registration=panel, family=NOISY):
            if row['regime'] not in REGIMES:
                continue
            observed[row['regime']].add(row['draw'])
            for phase, clock in zip(LATE, row['clocks'], strict=True):
                for arm in ARMS:
                    groups[row['regime'], phase, arm].append(examine(row, arm, clock, phase))
    if set(observed) != set(REGIMES) or any(len(ids) != DRAWS_PER_LAW for ids in observed.values()):
        raise ValueError('the diagnostic needs all ordinary draws from its three prespecified shards')
    rows = []
    events = ('active', 'readout_active', 'measured_polarity', 'measured_report', 'first_candidates', 'ever_approved',
              'warm_active', 'new_active')
    for (law, phase, arm), trials in sorted(groups.items()):
        counts = Counter({name: sum(row[name] for row in trials) for name in events})
        readout_payoffs = [row['raw_gain'] for row in trials if row['readout_active']]
        other_payoffs = [row['raw_gain'] for row in trials if row['active'] and not row['readout_active']]
        rows.append(dict(regime=law, phase=phase, arm=arm, draws=len(trials), offered=mean(row['offered'] for row in trials),
                         mean_active_readout_gain=mean(readout_payoffs) if readout_payoffs else None,
                         mean_active_other_gain=mean(other_payoffs) if other_payoffs else None, **counts))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
