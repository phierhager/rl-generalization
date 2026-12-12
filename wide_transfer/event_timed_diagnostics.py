"""Attribute remaining headroom to event evidence, audit, and policy quality."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer import event_timed_panel as panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import ARMS, EVENT, MINIMUM_OCCURRENCES, compile_program, event_program
from wide_transfer.event_timed_study import matrix
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import FALLBACK
from wide_transfer.triggered_audit_transfer import MIN_GAIN, PHASES, RISK


def stage(record, clock, floor):
    budget, repair = record['budget'], record['repair']
    if budget is None or budget['start'] > clock:
        return 'before_alarm'
    if budget['status'] == 'admission_refused':
        return 'admission_refused'
    if budget['finish'] > clock:
        return 'audit_in_progress' if budget.get('fit_finished', clock + 1) <= clock else 'fit_in_progress'
    if repair is None:
        return f"exhausted_{budget['stage']}"
    prior, trials = repair['scheduled'], repair['event_evidence']
    if prior is None:
        return 'no_scheduled_candidate'
    if prior[1] is not None:
        return 'retained_recourse'
    if len(prior[0]) < 2:
        return 'single_intervention'
    if trials is None:
        return 'event_budget_unavailable'
    if not trials['patterns']:
        return 'no_supported_marker'
    if max(trials['exposures']) < MINIMUM_OCCURRENCES:
        return 'too_few_events'
    if trials['winner'] is None:
        return 'no_eligible_event_lift'
    if min(trials['challenged']) < floor:
        return 'event_challenge_rejected'
    if not event_program(repair['candidate']):
        return 'scheduled_retained'
    proof = repair['proof']
    if not repair['approved']:
        low_gain = proof['lower_gain'] < MIN_GAIN
        unsafe = max(proof['harm_upper'], proof['conditional_harm_upper']) > RISK
        reasons = {(True, True): 'gain_and_harm_rejected', (True, False): 'gain_rejected',
                   (False, True): 'harm_rejected', (False, False): 'scope_rejected'}
        return reasons[low_gain, unsafe]
    if any(repair['finish'] < alarm['time'] <= clock for alarm in record['alarms']):
        return 'event_withdrawn'
    return 'event_live'


def classify_marker(policy, path, horizon):
    if not path:
        return 'not_reached'
    context = policy.start(path[0])
    for age, reading in enumerate(path):
        remaining = horizon - age
        if policy.matches(context):
            proposed = policy.choices.get(reading, policy.default)
            if proposed is None or proposed == policy.reference.action(context.reference, remaining):
                return 'no_change'
            return 'repeat_veto' if proposed in context.deviations else 'eligible'
        if age + 1 < len(path):
            action = policy.action(context, remaining)
            context = policy.advance(context, action, path[age + 1])
    return 'not_reached'


def analyze_markers(reference, repair, horizon):
    prior, evidence = repair['scheduled'], repair['event_evidence']
    for pattern in evidence['patterns']:
        program = prior[0], (EVENT, *evidence['window'], *pattern)
        policy = compile_program(reference, program, horizon).base
        for path in evidence['paths']:
            yield classify_marker(policy, path, horizon)


def summarize(source, output):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('analysis requires the complete event timing qualification archives')
    roster = {(family, law, draw) for family in panel.FAMILIES
              for law, draw in product(panel.regimes(family), panel.DRAWS)}
    statuses, gaps = defaultdict(list), defaultdict(list)
    markers, candidates = defaultdict(Counter), defaultdict(Counter)
    seal = panel.lock()
    references = {family: DeadlineController(panel.reference(SimpleNamespace(
        interface=SimpleNamespace(horizon=spec.horizon, fallback=FALLBACK))))
        for family, spec in panel.FAMILIES.items() if spec.qualified}
    for path in files:
        _, raw = verified_shard(path, seal)
        for row in raw:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            roster.remove((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            baseline, witness, ceiling = row['baseline']['value'], row['witness']['value'], row['ceiling']
            repair = row['arms'][ARMS[1]]['repair']
            if repair is not None and repair['finish'] <= row['clocks'][-1] and repair['event_evidence'] is not None:
                counts = markers[family, law]
                counts['fits'] += 1
                counts['nominated'] += len(repair['event_evidence']['patterns'])
                counts.update(analyze_markers(references[family], repair, panel.FAMILIES[family].horizon))
                evidence = repair['event_evidence']
                for index, (kind, token) in enumerate(evidence['patterns']):
                    counts = candidates[family, law, kind, token]
                    counts['nominated'] += 1
                    counts['executed_on_three'] += evidence['exposures'][index] >= MINIMUM_OCCURRENCES
                    selected = evidence['winner'] == index
                    counts['selected'] += selected
                    counts['approved'] += selected and repair['approved'] and event_program(repair['candidate'])
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                comparator = row['arms'][ARMS[0]]['scores'][phase]['offered_value']
                for arm in ARMS:
                    result = row['arms'][arm]
                    measured = result['scores'][phase]
                    live = measured['active']
                    label = stage(result, clock, panel.enforced_floor(family, law))
                    gain = measured['offered_value'] - baseline
                    statuses[family, law, phase, arm, label].append((live, gain, measured['offered_value'] - comparator,
                                                                    measured['guarded']['event']))
                    gaps[family, law, phase, arm].append((
                        ceiling - baseline, ceiling - witness, (1. - OPERATIONAL) * (witness - baseline),
                        OPERATIONAL * (witness - baseline) if not live else 0.,
                        OPERATIONAL * (witness - measured['guarded']['value']) if live else 0.))
    if roster:
        raise ValueError('analysis requires the original complete registered draw identities')

    stages, deficits = [], []
    for (family, law, phase, arm, label), values in sorted(statuses.items()):
        activity, gain, difference, events = zip(*values, strict=True)
        stages.append(dict(family=family, regime=law, phase=phase, arm=arm, stage=label, draws=len(values),
                           active=sum(activity), mean_gain=mean(gain), paired_contribution=sum(difference) / len(panel.DRAWS),
                           operational_event_rate=OPERATIONAL * mean(events)))
    for (family, law, phase, arm), values in sorted(gaps.items()):
        oracle, witness, assignment, unavailable, active = (mean(v) for v in zip(*values, strict=True))
        deficits.append(dict(family=family, regime=law, phase=phase, arm=arm, beyond_witness=witness / oracle,
                             assignment_gap=assignment / oracle, availability_gap=unavailable / oracle,
                             active_quality_gap=active / oracle))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', stages)
    write_csv(output / 'gain-gap.csv', deficits)
    write_csv(output / 'marker-support.csv', [dict(family=family, regime=law, **counts)
                                              for (family, law), counts in sorted(markers.items())])
    write_csv(output / 'marker-selection.csv', [dict(family=family, regime=law, kind=kind, token=token, **counts)
                                                for (family, law, kind, token), counts in sorted(candidates.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
