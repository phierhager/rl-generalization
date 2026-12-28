"""Bound gain from restoring policy availability on verified substitute draws."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recourse_substitute_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import REGIMES
from wide_transfer.recourse_substitute import ARMS
from wide_transfer.recourse_substitute_study import matrix
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_transfer import PHASES


IMPUTATIONS = ('skipped_repair', 'all_unavailable', 'active_quality')
TARGETS = (.8, .9)


def attainable(record, assessment, clock, baseline, ceiling):
    gain = assessment['offered_value'] - baseline
    maximum = OPERATIONAL * (ceiling - baseline)
    inactive = not assessment['active']
    skipped = inactive and record['repair'] is None and any(alarm['time'] <= clock for alarm in record['alarms'])
    return (maximum if skipped else gain, maximum if inactive else gain, gain if inactive else maximum)


def summarize(source, output):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('the sensitivity calculation requires the original complete substitute cohort')
    seal = panel.lock()
    families = tuple(name for name, family in panel.FAMILIES.items() if family.qualified)
    roster = set(product(families, REGIMES, panel.DRAWS))
    groups = {key: [] for key in product(families, REGIMES, PHASES)}
    for path in files:
        _, records = verified_shard(path, seal)
        for row in records:
            family, regime, draw = (row[key] for key in ('family', 'regime', 'draw'))
            if not panel.FAMILIES[family].qualified or regime not in REGIMES:
                continue
            roster.remove((family, regime, draw))
            record = row['arms'][ARMS[1]]
            baseline, witness, ceiling = row['baseline']['value'], row['witness']['value'], row['ceiling']
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                assessment = record['scores'][phase]
                gain = assessment['offered_value'] - baseline
                groups[family, regime, phase].append((witness - baseline, ceiling - baseline, gain,
                                                     *attainable(record, assessment, clock, baseline, ceiling)))
    if roster:
        raise ValueError('the sensitivity input omitted registered ordinary draws')
    tail = .05 / (len(groups) * len(IMPUTATIONS) * len(TARGETS))
    rows = []
    for (family, law, phase), records in groups.items():
        witness, ceiling, actual, *alternatives = zip(*records, strict=True)
        denominator = mean(ceiling)
        for unknowns, gains in zip(IMPUTATIONS, alternatives, strict=True):
            row = dict(family=family, regime=law, phase=phase, imputation=unknowns,
                       actual_fraction=mean(actual) / denominator, optimistic_fraction=mean(gains) / denominator,
                       feasible_witness_fraction=mean(witness) / denominator, tail=tail)
            for target in TARGETS:
                lower = paired_lower([target * possible - gain for possible, gain in zip(witness, gains, strict=True)], tail)
                row[f'shortfall_lower_{round(target * 100)}'] = lower
            rows.append(row)
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
