"""Attribute metered gain to repairs completed after the original admission limit."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import repair_admission_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_admission import ARMS
from wide_transfer.repair_admission_study import matrix
from wide_transfer.triggered_audit_transfer import PHASES


def outcome(control, treatment, clock):
    fixed, metered = control['budget'], treatment['budget']
    if metered is None or metered['start'] > clock:
        return 'before_alarm'
    if fixed['status'] != 'admission_refused':
        return 'fixed_admitted'
    if metered['status'] == 'admission_refused':
        return 'metered_refused'
    if metered['finish'] > clock:
        return 'audit_in_progress' if metered.get('fit_finished', clock + 1) <= clock else 'fit_in_progress'
    if metered['status'] == 'fit_exhausted':
        return f"exhausted_{metered['stage']}"
    repair = treatment['repair']
    if repair['candidate'] is None:
        return 'no_candidate'
    if not repair['approved']:
        return 'not_certified'
    if any(repair['finish'] < alarm['time'] <= clock for alarm in treatment['alarms']):
        return 'recertified_and_withdrawn'
    return 'late_active'


def summarize(source, output):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('late-repair diagnostics require all original raw qualification archives')
    roster = {(family, law, draw) for family in panel.FAMILIES
              for law, draw in product(panel.regimes(family), panel.DRAWS)}
    stages, gain_gaps = defaultdict(list), defaultdict(list)
    seal = panel.lock()
    for path in files:
        _, raw = verified_shard(path, seal)
        for row in raw:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            roster.remove((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            control, treatment = (row['arms'][arm] for arm in ARMS)
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                status = outcome(control, treatment, clock)
                earlier, later = (record['scores'][phase] for record in (control, treatment))
                delta = later['offered_value'] - earlier['offered_value']
                if delta != 0. and status != 'late_active':
                    raise ValueError('the gain changed outside the late-admission comparison')
                budget = treatment['budget']
                elapsed = (min(budget['finish'], clock) - budget['start']) if budget and budget['start'] <= clock else 0
                after_audit = bool(treatment['repair'] and treatment['repair']['approved']
                                   and any(treatment['repair']['finish'] < time <= clock for time in treatment['live_losses']))
                stages[family, law, phase, status].append((elapsed, delta, after_audit))
                baseline, witness, ceiling = row['baseline']['value'], row['witness']['value'], row['ceiling']
                for arm, score in zip(ARMS, (earlier, later), strict=True):
                    gain_gaps[family, law, phase, arm].append((
                        ceiling - baseline, ceiling - witness, (1. - OPERATIONAL) * (witness - baseline),
                        OPERATIONAL * (witness - baseline) if not score['active'] else 0.,
                        OPERATIONAL * (witness - score['guarded']['value']) if score['active'] else 0.))
    if roster:
        raise ValueError('late-repair diagnostics must cover the complete paired draw roster')

    status_rows, gap_rows = [], []
    for (family, law, phase, status), values in sorted(stages.items()):
        elapsed, gain, harm = zip(*values, strict=True)
        status_rows.append(dict(family=family, regime=law, phase=phase, stage=status, draws=len(values),
                                mean_elapsed=mean(elapsed), gain_mean=mean(gain),
                                cohort_gain_contribution=sum(gain) / len(panel.DRAWS),
                                post_audit_operational_loss=sum(harm)))
    for (family, law, phase, arm), values in sorted(gain_gaps.items()):
        oracle, witness, assignment, unavailable, active = (mean(v) for v in zip(*values, strict=True))
        gap_rows.append(dict(family=family, regime=law, phase=phase, arm=arm, beyond_witness=witness / oracle,
                             random_assignment=assignment / oracle, availability_gap=unavailable / oracle,
                             active_quality_gap=active / oracle))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', status_rows)
    write_csv(output / 'gain-gap.csv', gap_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
