"""Measure support reuse and its contribution to independently offered gain."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import shared_event_panel as panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_marker_bank import ranked_patterns
from wide_transfer.event_timed_repair import MINIMUM_LIFT, MINIMUM_OCCURRENCES, event_program
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.matched_assignment_test import check_counts
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import FALLBACK
from wide_transfer.shared_event_log import ARMS, compatibility, logger_bank
from wide_transfer.shared_event_study import matrix
from wide_transfer.triggered_audit_transfer import PHASES


def marker_at(record, clock):
    lease = live_at(record['timeline'], clock)
    if lease is not None and event_program(lease[0]):
        return tuple(lease[0][1][-2:])
    return None


def category(prior, treatment, clock):
    original, shared = (marker_at(record, clock) for record in (prior, treatment))
    if shared is None:
        return 'neither_event_live' if original is None else 'separate_event_only'
    if shared == original:
        return 'same_event_live'
    old = prior['repair']
    compared = () if old is None or old['event_evidence'] is None else tuple(map(tuple, old['event_evidence']['patterns']))
    return 'new_marker_live' if shared not in compared else 'previously_screened_marker_live'


def aggregate_evidence(repair, counts, witness_marker, floor):
    if repair is None:
        return
    counts['repairs'] += 1
    evidence = repair['event_evidence']
    if evidence is None:
        return
    patterns = tuple(map(tuple, evidence['patterns']))
    counts['tested'] += 1
    counts['markers'] += len(patterns)
    scheduled_age = repair['scheduled'][0][-1][0]
    counts['witness_marker_eligible'] += witness_marker in ranked_patterns(
        evidence['paths'], evidence['window'], scheduled_age)
    counts['witness_marker_in_bank'] += witness_marker in patterns
    winner = evidence['winner']
    counts['ordinary_selected'] += winner is not None
    counts['witness_marker_selected'] += winner is not None and patterns[winner] == witness_marker
    counts['passed_challenge'] += event_program(repair['candidate'])
    counts['approved_event'] += repair['approved'] and event_program(repair['candidate'])
    if 'log' in evidence:
        estimates = evidence['estimates']
        counts['trials'] += len(evidence['log'])
        counts['credited_paths'] += sum(estimates['matches'])
        counts['credited_interventions'] += sum(estimates['exposures'])
        averages, exposures, minima = (estimates[name] for name in ('means', 'exposures', 'minima'))
    else:
        branches = evidence['branches']
        trials = sum(map(len, branches))
        counts['trials'] += trials
        counts['credited_paths'] += trials
        exposures = evidence['exposures']
        counts['credited_interventions'] += sum(exposures)
        averages, minima = tuple(map(mean, branches)), tuple(map(min, branches))
    if witness_marker in patterns:
        index = patterns.index(witness_marker)
        supported = exposures[index] >= MINIMUM_OCCURRENCES
        benign = supported and minima[index] >= floor
        counts['witness_marker_with_matches'] += supported
        counts['witness_marker_benign'] += benign
        counts['witness_marker_above_schedule'] += benign and averages[index] > mean(evidence['baseline']) + MINIMUM_LIFT


def summarize(source, output, check_assignments=False):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('use every raw archive from the shared event qualification')
    roster = {(family, law, draw) for family in panel.FAMILIES
              for law, draw in product(panel.regimes(family), panel.DRAWS)}
    tallies, values, gaps, labels = defaultdict(Counter), defaultdict(list), defaultdict(list), defaultdict(list)
    seal = panel.lock()
    for path in files:
        _, outcomes = verified_shard(path, seal)
        for row in outcomes:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            roster.remove((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            witness_marker = 'enter', panel.MECHANISMS[family].marker + 1
            control, treatment = (row['arms'][arm] for arm in ARMS)
            if check_assignments and law == 'dynamics':
                collect_assignments(row, family, treatment, labels)
            baseline, witness, ceiling = row['baseline']['value'], row['witness']['value'], row['ceiling']
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                label = category(control, treatment, clock)
                left, right = (record['scores'][phase]['offered_value'] for record in (control, treatment))
                values[family, law, phase, label].append(right - left)
                for arm in ARMS:
                    record = row['arms'][arm]
                    score = record['scores'][phase]
                    key = family, law, phase, arm
                    counts = tallies[key]
                    counts['draws'] += 1
                    counts['active'] += score['active']
                    counts['event_live'] += marker_at(record, clock) is not None
                    repair = record['repair']
                    if repair is not None and row['switch'] <= repair['start'] <= repair['finish'] <= clock:
                        aggregate_evidence(repair, counts, witness_marker, panel.FAMILIES[family].baseline)
                    gaps[key].append((ceiling - baseline, ceiling - witness,
                                      (1. - OPERATIONAL) * (witness - baseline),
                                      OPERATIONAL * (witness - baseline) if not score['active'] else 0.,
                                      OPERATIONAL * (witness - score['guarded']['value']) if score['active'] else 0.))
    if roster:
        raise ValueError('analysis requires the original complete draw roster')

    stages, effects, decomposition = [], [], []
    for (family, law, phase, arm), counts in sorted(tallies.items()):
        stages.append(dict(family=family, regime=law, phase=phase, arm=arm, **counts))
        oracle, witness, assignment, unavailable, active = (mean(v) for v in zip(*gaps[family, law, phase, arm], strict=True))
        decomposition.append(dict(family=family, regime=law, phase=phase, arm=arm, beyond_witness=witness / oracle,
                                  role_gap=assignment / oracle, unavailable_gap=unavailable / oracle, quality_gap=active / oracle))
    for (family, law, phase, label), differences in sorted(values.items()):
        effects.append(dict(family=family, regime=law, phase=phase, status=label, draws=len(differences),
                            mean_difference=mean(differences), cohort_contribution=sum(differences) / len(panel.DRAWS)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', stages)
    write_csv(output / 'marker-effects.csv', effects)
    write_csv(output / 'gain-gap.csv', decomposition)
    if check_assignments:
        checks = []
        for (family, outcome_group), samples in sorted(labels.items()):
            observed, probabilities = zip(*samples, strict=True)
            test = check_counts(np.asarray(observed, dtype=bool), probabilities)
            checks.append(dict(family=family, outcome_group=outcome_group, **asdict(test)))
        write_csv(output / 'assignment-conditions.csv', checks)


def collect_assignments(row, family, treatment, labels):
    repair = treatment['repair']
    if repair is None or repair['event_start'] < row['switch'] or repair['event_evidence'] is None:
        return
    evidence = repair['event_evidence']
    if not evidence['log']:
        return
    horizon = panel.FAMILIES[family].horizon
    interface = SimpleNamespace(horizon=horizon, fallback=FALLBACK)
    reference = DeadlineController(panel.reference(SimpleNamespace(interface=interface)))
    _, policies = logger_bank(reference, repair['scheduled'][0], horizon, evidence['paths'], tuple(evidence['window']))
    in_group = [kind == 'enter' for kind, _ in evidence['patterns']]
    scheduled = mean(evidence['baseline'])
    for assigned, path, value in evidence['log']:
        compatible, _ = compatibility(policies, path, assigned, horizon)
        sample = in_group[assigned], sum(in_group[index] for index in compatible) / len(compatible)
        labels[family, 'all_ordinary'].append(sample)
        if value < scheduled:
            labels[family, 'below_scheduled_mean'].append(sample)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-assignments', action='store_true')
    args = parser.parse_args()
    summarize(args.source, args.output, args.check_assignments)
