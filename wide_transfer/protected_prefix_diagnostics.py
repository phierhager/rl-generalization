"""Locate unavailable repairs and remaining control quality in a complete audit panel."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.feedback_composition_diagnostics import record_latency
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import matrix, roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def report(source, output):
    expected = {f'{job["family"]}-{job["shard"]}.jsonl.gz': job for job in matrix(design)['include']}
    paths = sorted(source.glob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('latency measurements require every registered source archive')
    seal = design.lock()
    counts = defaultdict(Counter)
    elapsed = defaultdict(lambda: defaultdict(list))
    gains = defaultdict(lambda: defaultdict(list))
    for path in paths:
        job = expected[path.name]
        identities = set(roster(design, job['family'], job['shard']))
        _, rows = verified_shard(path, seal)
        for row in rows:
            family, law, draw = row['family'], row['regime'], row['draw']
            identities.remove((family, law, draw))
            if not design.FAMILIES[family].qualified:
                continue
            floor = row['baseline']['value']
            width = row['ceiling'] - floor
            for arm in ARMS:
                outcome = row['arms'][arm]
                for phase, clock in zip(PHASES, row['clocks'], strict=True):
                    key = family, law, phase, arm
                    status, times, quality = counts[key], elapsed[key], gains[key]
                    status['draws'] += 1
                    record_latency(status, times, row, outcome, phase, clock, outcome['repair'], outcome['budget'])
                    score = outcome['scores'][phase]
                    quality['offered_oracle_share'].append((score['offered_value'] - floor) / width)
                    if score['active']:
                        quality['active_oracle_share'].append((score['guarded']['value'] - floor) / width)
                        quality['both_feedback_executed_when_active'].append(score['guarded']['double_followup'])
                    repair = outcome['repair']
                    if repair is None or repair['start'] < row['switch'] or repair.get('audit_log') is None:
                        continue
                    log = repair['audit_log']
                    if log['start'] < clock < repair['finish']:
                        samples = [record for record in log['episodes'] if record[4] <= clock]
                        times['pending_independent_episodes'].append(len(samples))
                        times['pending_exposed_candidate'].append(sum(cand and exposed for cand, exposed, *_ in samples))
                        status['pending_independent_audit'] += 1
                    if repair['approved'] and repair['finish'] <= clock:
                        times['released_independent_episodes'].append(len(log['episodes']))
                        times['released_independent_interactions'].append(repair['finish'] - log['start'])
        if identities:
            raise ValueError('the original source omitted a registered draw')
    table = []
    for key, status in sorted(counts.items()):
        family, law, phase, arm = key
        table.append(dict(family=family, regime=law, phase=phase, arm=arm, **status,
                          **{f'{name}_median': median(values) for name, values in elapsed[key].items()},
                          **{name: mean(values) for name, values in gains[key].items()},
                          ideal_offered_share=OPERATIONAL * status['active'] / status['draws']))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'latency.csv', table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
