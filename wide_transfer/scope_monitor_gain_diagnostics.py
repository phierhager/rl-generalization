"""Decompose observed oracle gaps at the final scope-monitor checkpoint."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import REGIMES
from wide_transfer import scope_monitor_panel as panel
from wide_transfer.scope_monitor_transfer import ARMS


def varies(plan):
    for _, default, commands in plan:
        rules = dict(commands)
        if rules.get(1, default) != rules.get(2, default):
            return True
    return False


def summarize(family, law, rows):
    gaps = defaultdict(list)
    responsive = responsive_repaired = approved = active = 0
    for row in rows:
        record = row['arms'][ARMS[1]]
        clock = row['clocks'][-1]
        current = live_at(record['timeline'], clock)
        witness = row['witness']['value']
        reference = row['baseline']['value']
        guarded = record['scores']['final']['guarded']['value']
        if current is not None:
            active += 1
            responsive += varies(current[0])
        repair = record['repair']
        if repair and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= clock:
            approved += 1
            responsive_repaired += varies(repair['candidate'])
        gaps['beyond_witness'].append(row['ceiling'] - witness)
        gaps['operational_mix'].append((1. - OPERATIONAL) * (witness - reference))
        gaps['unavailable'].append(OPERATIONAL * (witness - reference) if current is None else 0.)
        gaps['active_policy_gap'].append(OPERATIONAL * (witness - guarded) if current is not None else 0.)
    oracle = mean(row['ceiling'] - row['baseline']['value'] for row in rows)
    parts = {name: mean(values) / oracle for name, values in gaps.items()}
    target = mean(row['ceiling'] - row['arms'][ARMS[1]]['scores']['final']['offered_value'] for row in rows) / oracle
    if not isclose(sum(parts.values()), target, abs_tol=1e-12):
        raise ValueError('the components must reconcile to the oracle gap')
    return dict(family=family, regime=law, active=active, responsive=responsive, approved=approved,
                responsive_repaired=responsive_repaired, **parts)


def report(source, output):
    seal = panel.lock()
    counts = defaultdict(list)
    for path in sorted(source.rglob('*.jsonl.gz')):
        _, rows = verified_shard(path, seal)
        for row in rows:
            if row['regime'] in REGIMES:
                counts[row['family'], row['regime']].append(row)
    expected = {(family, law) for family, spec in panel.FAMILIES.items() if spec.qualified for law in REGIMES}
    if set(counts) != expected:
        raise ValueError('the gain report requires every ordinary condition')
    results = []
    for (family, law), rows in sorted(counts.items()):
        if len(rows) != len(panel.DRAWS) or {row['draw'] for row in rows} != set(panel.DRAWS):
            raise ValueError(f'incomplete gain roster in {family}/{law}')
        results.append(summarize(family, law, rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    report(arguments.source, arguments.output)
