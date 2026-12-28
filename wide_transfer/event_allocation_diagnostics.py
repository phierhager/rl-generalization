"""Decompose support, selection and release outcomes on the sealed trial panel."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer import event_allocation_panel as panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_evaluation import ARMS, CONTROLS, TREATMENT
from wide_transfer.event_allocation_study import matrix, roster
from wide_transfer.event_timed_diagnostics import classify_marker
from wide_transfer.event_timed_repair import MINIMUM_OCCURRENCES
from wide_transfer.event_trial_allocation import mass, overlap
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.matched_assignment_test import check_sequential
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import FALLBACK
from wide_transfer.shared_event_diagnostics import aggregate_evidence, category, marker_at
from wide_transfer.shared_event_log import compatibility, logger_bank
from wide_transfer.triggered_audit_transfer import PHASES


def forecast_counts(evidence, prior, family, arm, counts, assignments):
    """Compare predictions from the six discovery paths with independent logging trials."""
    patterns = tuple(map(tuple, evidence['patterns']))
    marker = panel.event_marker(family)
    if not patterns or (marker not in patterns and arm != TREATMENT):
        return
    witness = patterns.index(marker) if marker in patterns else None
    horizon = panel.FAMILIES[family].horizon
    interface = SimpleNamespace(horizon=horizon, fallback=FALLBACK)
    reference = DeadlineController(panel.reference(SimpleNamespace(interface=interface)))
    _, policies = logger_bank(reference, prior[0], horizon, evidence['paths'], evidence['window'])
    if witness is not None:
        counts['fits'] += 1
        probabilities = overlap(policies, evidence['paths'], horizon)[witness]
        counts['fits_with_no_forecast_match'] += max(probabilities) == 0.
        for path in evidence['paths']:
            counts[classify_marker(policies[witness].base, path, horizon)] += 1
        n = len(evidence['log'])
        for name, probability in (('direct_only', probabilities[witness]), ('uniform', mean(probabilities))):
            counts[f'three_match_probability_{name}_total'] += sum(
                mass(n, hits, probability) for hits in range(MINIMUM_OCCURRENCES, n + 1))
    arrivals = tuple(kind == 'enter' for kind, _ in patterns)
    baseline = mean(evidence['baseline'])
    executed = 0
    weights_all, weights_changed = [], []
    for entry in evidence['log']:
        if arm == TREATMENT:
            assigned, weights, path, value = entry
        else:
            assigned, path, _ = entry
            weights = (1,) * len(policies)
        eligible, changed = compatibility(policies, path, assigned, horizon)
        path_weight = sum(weights[index] for index in eligible)
        if arm == TREATMENT:
            probability = sum(weights[index] for index in eligible if arrivals[index]) / path_weight
            assignments.append((arrivals[assigned], probability, value < baseline))
        if witness is None:
            continue
        matched = witness in eligible
        hit = matched and changed
        estimate = probabilities[assigned]
        counts['trials'] += 1
        counts['observed'] += hit
        counts['forecast'] += estimate
        counts['brier_total'] += (estimate - hit) ** 2
        counts['unexpected_matches'] += estimate == 0. and hit
        if executed < MINIMUM_OCCURRENCES:
            counts['trials_before_three'] += 1
            counts['observed_before_three'] += hit
            counts['forecast_before_three'] += estimate
        executed += hit
        if matched:
            weight = sum(weights) / path_weight
            weights_all.append(weight)
            if hit:
                weights_changed.append(weight)
    if witness is None:
        return
    if executed != evidence['estimates']['exposures'][witness]:
        raise ValueError('the witness forecast must reproduce the reported intervention credits')
    for name, weights in (('available', weights_all), ('changed', weights_changed)):
        if weights:
            counts[f'{name}_effective_count'] += sum(weights) ** 2 / sum(weight * weight for weight in weights)


def stage_counts(record, row, phase, clock, counts):
    counts['draws'] += 1
    counts['composed'] += record['selected'] is not None
    proof = record['initial_proof']
    counts['initially_certified'] += bool(proof and proof['approved'])
    counts['alarm_after_change'] += any(row['switch'] <= event['time'] <= clock for event in record['alarms'])
    counts['active'] += record['scores'][phase]['active']
    counts['event_live'] += marker_at(record, clock) is not None
    counts['actual_event_use'] += OPERATIONAL * record['scores'][phase]['guarded']['event']
    repair = record['repair']
    if repair is not None and row['switch'] <= repair['start'] <= repair['finish'] <= clock:
        counts['recertified'] += repair['approved']
        aggregate_evidence(repair, counts, panel.event_marker(row['family']), panel.FAMILIES[row['family']].baseline)


def summarize(source, output):
    jobs = matrix(panel)['include']
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != set(expected):
        raise ValueError('the diagnostics require the complete registered qualification')
    seal = panel.lock()
    stages, forecasts, effects, gaps = defaultdict(Counter), defaultdict(Counter), defaultdict(list), defaultdict(list)
    assignments = defaultdict(list)
    for path in files:
        _, records = verified_shard(path, seal)
        job = expected[path.name]
        identities = set(roster(panel, job['family'], job['shard']))
        for row in records:
            family, regime, draw = (row[key] for key in ('family', 'regime', 'draw'))
            identities.remove((family, regime, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            treatment = row['arms'][TREATMENT]
            baseline, witness, ceiling = row['baseline']['value'], row['witness']['value'], row['ceiling']
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                for arm in ARMS:
                    record = row['arms'][arm]
                    key = family, regime, phase, arm
                    stage_counts(record, row, phase, clock, stages[key])
                    score = record['scores'][phase]
                    gaps[key].append((ceiling - baseline, ceiling - witness,
                                      (1. - OPERATIONAL) * (witness - baseline),
                                      OPERATIONAL * (witness - baseline) if not score['active'] else 0.,
                                      OPERATIONAL * (witness - score['guarded']['value']) if score['active'] else 0.))
                for arm in CONTROLS:
                    control = row['arms'][arm]
                    label = category(control, treatment, clock)
                    effect = treatment['scores'][phase]['offered_value'] - control['scores'][phase]['offered_value']
                    effects[family, regime, phase, arm, label].append(effect)
            if regime == 'dynamics':
                for arm in (CONTROLS[1], TREATMENT):
                    repair = row['arms'][arm]['repair']
                    if repair is not None and repair['event_start'] >= row['switch'] and repair['event_evidence'] is not None:
                        forecast_counts(repair['event_evidence'], repair['scheduled'], family, arm,
                                        forecasts[family, arm], assignments[family])
        if identities:
            raise ValueError('the diagnostics found a missing draw')

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', [dict(family=f, regime=r, phase=p, arm=a, **values)
                                     for (f, r, p, a), values in sorted(stages.items())])
    write_csv(output / 'marker-effects.csv', [dict(family=f, regime=r, phase=p, control=c, status=s, draws=len(values),
                                                  mean_difference=mean(values), cohort_contribution=sum(values) / len(panel.DRAWS))
                                             for (f, r, p, c, s), values in sorted(effects.items())])
    breakdown = []
    for (family, regime, phase, arm), values in sorted(gaps.items()):
        oracle, beyond, role, unavailable, quality = (mean(group) for group in zip(*values, strict=True))
        breakdown.append(dict(family=family, regime=regime, phase=phase, arm=arm, beyond_witness=beyond / oracle,
                              role_gap=role / oracle, unavailable_gap=unavailable / oracle, quality_gap=quality / oracle))
    write_csv(output / 'gain-gap.csv', breakdown)
    calibration = []
    for (family, arm), counts in sorted(forecasts.items()):
        if counts['trials']:
            calibration.append(dict(family=family, arm=arm, **counts,
                                    witness_brier=counts['brier_total'] / counts['trials'],
                                    average_available_ess=counts['available_effective_count'] / counts['fits'],
                                    average_changed_ess=counts['changed_effective_count'] / counts['fits'],
                                    direct_three_match_forecast=counts['three_match_probability_direct_only_total'] / counts['fits'],
                                    uniform_three_match_forecast=counts['three_match_probability_uniform_total'] / counts['fits']))
    write_csv(output / 'witness-match-forecast.csv', calibration)
    checks = []
    family_count = sum(spec.qualified for spec in panel.FAMILIES.values())
    alpha = .05 / (2 * family_count)
    for family, samples in sorted(assignments.items()):
        if samples:
            observed, probabilities, low = zip(*samples, strict=True)
            for outcome_group, mask in (('all_ordinary', None), ('below_scheduled_mean', low)):
                result = check_sequential(observed, probabilities, mask, alpha=alpha)
                checks.append(dict(family=family, outcome_group=outcome_group, alpha=alpha, **asdict(result)))
    write_csv(output / 'assignment-conditions.csv', checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
