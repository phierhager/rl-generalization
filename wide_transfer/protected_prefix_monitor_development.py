"""Compare drift monitors at matched observation counts and disclosed calibrations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.protected_prefix_replay import COHORTS, read_cases
from wide_transfer.scope_shift_monitor import MONITOR_TAIL, ScopeAudit, ScopeShift
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


JUMPS = (0., .08, .18)
REPEATS = 16
ARMS = ('fixed_audit', 'stopped_audit', 'common_rate')


def known_boundary_power(before, after, earlier, later, alpha=MONITOR_TAIL):
    """Upper-bound alarm power by fixing the boundary and one stationary null rate."""
    if not (0 <= before <= 1 and 0 <= after <= 1 and earlier > 0 and later > 0 and 0 < alpha < 1):
        raise ValueError('provide bounded rates, positive sample sizes and a valid test size')
    if before == after:
        return alpha
    pooled = (earlier * before + later * after) / (earlier + later)
    first, second = np.arange(earlier + 1), np.arange(later + 1)
    null = binom.logpmf(first, earlier, pooled)[:, None] + binom.logpmf(second, later, pooled)[None, :]
    shifted = binom.logpmf(first, earlier, before)[:, None] + binom.logpmf(second, later, after)[None, :]
    order = np.argsort((shifted - null).ravel())[::-1]
    p_null, p_shifted = np.exp(null.ravel()[order]), np.exp(shifted.ravel()[order])
    cumulative = np.cumsum(p_null)
    last = np.searchsorted(cumulative, alpha, side='right')
    used = cumulative[last - 1] if last else 0.
    power = p_shifted[:last].sum() + (alpha - used) / p_null[last] * p_shifted[last]
    return float(min(1., power))


def time_of_alarm(watch, observations):
    return next((index for index, value in enumerate(observations, 1) if watch.add(value)), None)


def simulate(case):
    cohort, family, draw, full, early = case
    nominal = full.withdrawals / full.trials
    rows = []
    for lift in JUMPS:
        changed = min(1., nominal + lift)
        capacities = {}
        for replicate in range(REPEATS):
            rng = Random(f'prefix-scope-monitor:{cohort}:{family}:{draw}:{replicate}')
            shift = rng.randrange(20, 77)
            if shift not in capacities:
                capacities[shift] = known_boundary_power(nominal, changed, early.trials + shift, 128)
            observations = [rng.random() < (nominal if step < shift else changed) for step in range(shift + 128)]
            monitors = ScopeShift(full), ScopeShift(early), WithdrawalChangeEvidence(early)
            alarms = {arm: time_of_alarm(watch, observations) for arm, watch in zip(ARMS, monitors, strict=True)}
            rows.append(dict(cohort=cohort, family=family, lift=lift, draw=draw, replicate=replicate, edit=shift,
                             nominal=nominal, full_upper=full.upper, prefix_upper=early.upper,
                             power_known_boundary=capacities[shift], **alarms))
    return rows


def inputs(cohort, source, evidence, draws):
    name, arm, _ = COHORTS[cohort]
    panel = import_module(f'wide_transfer.{name}_panel')
    with evidence.open() as handle:
        lookup = {(row['family'], int(row['draw'])): row for row in DictReader(handle)
                  if row['regime'] == 'dynamics' and row['prefix_monitor_trials']
                  and int(row['audit_started']) >= int(row['edit'])}
    for row in read_cases(panel, source, draws):
        family, draw = row['family'], row['draw']
        observed = lookup.get((family, draw)) if row['regime'] == 'dynamics' else None
        if observed is None:
            continue
        full = ScopeAudit(**row['arms'][arm]['repair']['scope_audit'])
        upper = full.upper + float(observed['withdrawal_upper_change'])
        prefix = ScopeAudit(int(observed['prefix_monitor_trials']), int(observed['prefix_monitor_events']), upper)
        yield cohort, family, draw, full, prefix


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['cohort'], row['family'], row['lift']), []).append(row)
    for (cohort, family, lift), group in sorted(groups.items()):
        result = dict(cohort=cohort, family=family, lift=lift, streams=len(group),
                      audits=len({row['draw'] for row in group}), nominal=mean(row['nominal'] for row in group),
                      full_upper=median(row['full_upper'] for row in group),
                      prefix_upper=median(row['prefix_upper'] for row in group),
                      power_known_boundary=mean(row['power_known_boundary'] for row in group),
                      streams_with_80_percent_power=sum(row['power_known_boundary'] >= .80 for row in group))
        for arm in ARMS:
            delays = [row[arm] - row['edit'] if row[arm] is not None else 129 for row in group]
            result.update({f'{arm}_prechange': sum(delay <= 0 for delay in delays),
                           f'{arm}_within_60': sum(1 <= delay <= 60 for delay in delays),
                           f'{arm}_within_128': sum(1 <= delay <= 128 for delay in delays),
                           f'{arm}_capped_delay': mean(min(129, max(0, delay)) for delay in delays)})
        yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=COHORTS, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cases = inputs(args.cohort, args.source, args.evidence, args.draws)
        rows = [row for trial in pool.map(simulate, cases, chunksize=2) for row in trial]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summarize(rows)))
