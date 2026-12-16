"""Locate scope widening, active control quality and unavailable recovery time."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import feedback_role_panel as design
from wide_transfer.feedback_composition_diagnostics import record_latency
from wide_transfer.feedback_role_guard import ARMS
from wide_transfer.feedback_role_study import matrix, roster
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.triggered_audit_transfer import PHASES


def opportunity(counts, qualities, row, phase, clock, treatment, control):
    scores, strict = (record['scores'][phase] for record in (treatment, control))
    baseline = row['baseline']['value']
    ceiling_gain = row['ceiling'] - baseline
    counts['draws'] += 1
    qualities['offered_oracle_share'].append((scores['offered_value'] - baseline) / ceiling_gain)
    qualities['strict_oracle_share'].append((strict['offered_value'] - baseline) / ceiling_gain)
    if scores['active']:
        qualities['active_oracle_share'].append((scores['guarded']['value'] - baseline) / ceiling_gain)
    repair = treatment['repair']
    if repair is None or repair['start'] > clock:
        return
    counts['repair_started_before_edit'] += repair['start'] < row['switch']
    if not row['switch'] <= repair['start'] <= repair['finish'] <= clock:
        return
    counts['finished_post_edit_repairs'] += 1
    receipt = repair['scope_fit']
    if receipt is None:
        return
    counts['scope_fitted'] += 1
    counts['scope_challenged'] += bool(receipt['challenge'])
    counts['scope_challenge_raw_loss'] += any(value < baseline for _, _, value in receipt['challenge'])
    counts['scope_supported'] += receipt['supported']
    counts['scope_approved'] += repair['approved'] and receipt['shared']
    _, (_, rules, _, _) = receipt['selected']
    counts['eligible_role_keys'] += len(rules)
    counts['eligible_role_keys_with_prior_response'] += sum(bool(previous) for _, _, _, previous in rules)
    if not repair['approved'] or not receipt['shared']:
        return
    counts['wider_executed_on_assessment'] += scores['guarded']['widened_scope'] > 0.
    qualities['wider_paired_gain'].append(scores['offered_value'] - strict['offered_value'])
    qualities['wider_fresh_execution'].append(OPERATIONAL * scores['guarded']['widened_scope'])
    qualities['wider_both_feedback'].append(OPERATIONAL * scores['guarded']['double_followup'])


def report(source, output):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)['include']}
    paths = sorted(source.glob('*.jsonl.gz'))
    if len(paths) != len(expected) or {p.name for p in paths} != set(expected):
        raise ValueError('provide every original qualification shard')
    statuses, stages = defaultdict(Counter), defaultdict(Counter)
    durations = defaultdict(lambda: defaultdict(list))
    qualities = defaultdict(lambda: defaultdict(list))
    for path in paths:
        job = expected[path.name]
        identities = set(roster(design, job['family'], job['shard']))
        _, rows = verified_shard(path, design.lock())
        for row in rows:
            family, law, draw = row['family'], row['regime'], row['draw']
            identities.remove((family, law, draw))
            if not design.FAMILIES[family].qualified:
                continue
            control, treatment = (row['arms'][arm] for arm in ARMS)
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                key = family, law, phase
                statuses[key]['draws'] += 1
                record_latency(statuses[key], durations[key], row, treatment, phase, clock,
                               treatment['repair'], treatment['budget'])
                opportunity(stages[key], qualities[key], row, phase, clock, treatment, control)
        if identities:
            raise ValueError('an original archive omitted registered identities')
    output.mkdir(parents=True, exist_ok=True)
    latency, scope = [], []
    for key, counts in sorted(statuses.items()):
        family, law, phase = key
        labels = dict(family=family, regime=law, phase=phase)
        latency.append(dict(**labels, **counts, **{f'{field}_median': median(items)
                            for field, items in durations[key].items()},
                            ideal_offered_share=OPERATIONAL * counts['active'] / counts['draws']))
        scope.append(dict(**labels, **stages[key], **{field: mean(items) for field, items in qualities[key].items()}))
    write_csv(output / 'latency.csv', latency)
    write_csv(output / 'scope.csv', scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
