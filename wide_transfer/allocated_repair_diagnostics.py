"""Decompose qualification availability, audit charges, and proposal quality."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair import ARMS
from wide_transfer.allocated_repair_study import matrix
from wide_transfer.feedback_composition_diagnostics import record_latency
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.triggered_audit_transfer import PHASES


def record_audit(row, arm, clock, counts, charges):
    repair = row['arms'][arm]['repair']
    if repair is None or repair['start'] < row['switch']:
        return
    screen = repair['feedback']
    if screen is not None and row['arms'][arm]['budget']['fit_finished'] <= clock:
        counts['feedback_fits'] += 1
        counts['two_corrections'] += len(screen['corrections']) == 2
        counts['wide_screens'] += 'wide_log' in screen
        counts['metered_screens'] += arm == ARMS[2] and 'wide_log' not in screen
        charges['feedback_interactions'].append(screen['interactions'])
    audit = repair['audit_log']
    if audit is None or clock < audit['start']:
        return
    trials = [entry for entry in audit['episodes'] if entry[4] <= clock]
    gain, harm = audit['first_gain'], audit['first_harm']
    if not trials:
        return
    counts['started_independent_audit'] += 1
    counts['cleared_gain'] += gain is not None and gain <= clock
    counts['cleared_both_harm_tests'] += harm is not None and harm <= clock
    counts['used_adapted_assignment'] += any(entry[-1] > .5 for entry in trials)
    counts['independent_audit_pending'] += clock < repair['finish']
    counts['stopped_unsafe'] += repair['finish'] <= clock and repair['proof']['rejected_unsafe']
    charges['independent_episodes'].append(len(trials))
    charges['independent_candidate_episodes'].append(sum(entry[0] for entry in trials))
    charges['independent_exposed_episodes'].append(sum(entry[0] and entry[1] for entry in trials))
    charges['independent_interactions'].append(trials[-1][4] - audit['start'])
    if gain is not None and gain <= clock:
        charges['first_gain_interactions'].append(gain - audit['start'])
    if harm is not None and harm <= clock:
        charges['first_joint_harm_interactions'].append(harm - audit['start'])


def report(source, output):
    expected = {f'{job["family"]}-{job["shard"]}.jsonl.gz': job for job in matrix(design)['include']}
    paths = sorted(source.glob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the diagnostic requires every original qualification shard')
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
                    record_audit(row, arm, clock, status, times)
                    score = outcome['scores'][phase]
                    quality['offered_oracle_share'].append((score['offered_value'] - floor) / width)
                    if score['active']:
                        quality['active_oracle_share'].append((score['guarded']['value'] - floor) / width)
                        quality['both_feedback_executed_when_active'].append(score['guarded']['double_followup'])
        if identities:
            raise ValueError(f'an original shard omitted registered identities in {path.name}')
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
