"""Trace late recovery and cue use in the verified feedback composition panel."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import feedback_composition_panel as design
from wide_transfer.feedback_composition import ARMS, MIN_GAIN, followup_program
from wide_transfer.feedback_composition_study import matrix, roster
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE
from wide_transfer.triggered_audit_transfer import PHASES


def record_latency(counts, durations, row, treatment, phase, clock, repair, budget):
    alarms = treatment['alarms']
    if treatment['scores'][phase]['active']:
        counts['active'] += 1
    elif not alarms or alarms[0]['time'] > clock:
        counts['inactive_before_first_alarm'] += 1
    elif repair is None:
        counts['aborted_repair'] += 1
    elif budget['fit_finished'] > clock:
        counts['fit_pending'] += 1
    elif repair['finish'] > clock:
        counts['audit_pending'] += 1
    elif not repair['approved']:
        counts['rejected_after_audit'] += 1
    else:
        counts['withdrawn_after_approval'] += 1
    if repair is not None and repair['approved'] and row['switch'] <= repair['start']:
        counts['ever_approved'] += 1
        durations['alarm_after_change'].append(repair['start'] - row['switch'])
        durations['fitting_interactions'].append(budget['fit_finished'] - repair['start'])
        durations['audit_interactions'].append(repair['finish'] - budget['fit_finished'])
        durations['release_after_change'].append(repair['finish'] - row['switch'])


def record_screen(counts, effects, row, treatment, control, phase, clock, repair):
    offered, comparison = (record['scores'][phase] for record in (treatment, control))
    effects['offered_value'].append(offered['offered_value'])
    effects['best_assessed_arm_value'].append(max(offered['offered_value'], comparison['offered_value']))
    effects['witness'].append(row['witness']['value'])
    if repair is None or not row['switch'] <= repair['start'] <= repair['finish'] <= clock:
        return
    counts['finished_repair'] += 1
    counts['parent'] += repair['parent'] is not None
    evidence = repair['feedback']
    if evidence is None:
        return
    model = design.MECHANISMS[row['family']]
    expected = dict(zip(model.feedback_tokens, (SECURE, REVERSE), strict=True))
    corrections = dict(evidence['corrections'])
    counts['feedback_screen'] += 1
    counts['nominated_both_task_cues'] += set(expected).issubset(evidence['cues'])
    counts['eligible_both_cues'] += len(corrections) == 2
    if row['regime'] == 'dynamics':
        counts['eligible_correct_pair'] += corrections == expected
    checks = evidence['comparison']
    counts['positive_single_comparison'] += bool(checks) and min(checks[1]) >= model.baseline and (
        mean(checks[1]) > mean(checks[0]) + MIN_GAIN)
    counts['positive_joint_comparison'] += len(checks) == 3 and min(checks[2]) >= model.baseline and (
        mean(checks[2]) > mean(checks[1]) + MIN_GAIN)
    proposal = repair['candidate']
    if not followup_program(proposal) or len(proposal[1][-1]) != 2:
        return
    counts['chosen_composition'] += 1
    if row['regime'] == 'dynamics':
        counts['chosen_correct_pair'] += corrections == expected
    counts['certified_composition'] += repair['approved']
    lease = live_at(treatment['timeline'], clock)
    counts['live_composition'] += lease is not None and lease[0] == proposal
    counts['executed_both_on_assessment'] += offered['guarded']['double_followup'] > 0.
    effects['offered_gain_difference_when_composed'].append(offered['offered_value'] - comparison['offered_value'])
    effects['both_cues_when_composed'].append(offered['guarded']['double_followup'])


def report(source, output):
    jobs = matrix(design)['include']
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    paths = sorted(source.glob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the diagnostics require the complete registered roster')
    seal = design.lock()
    stages, timing = defaultdict(Counter), defaultdict(Counter)
    effects = defaultdict(lambda: defaultdict(list))
    durations = defaultdict(lambda: defaultdict(list))
    for path in paths:
        job = expected[path.name]
        identities = set(roster(design, job['family'], job['shard']))
        _, rows = verified_shard(path, seal)
        for row in rows:
            identities.remove((row['family'], row['regime'], row['draw']))
            if 'baseline' not in row:
                continue
            control, treatment = (row['arms'][arm] for arm in ARMS)
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                key = row['family'], row['regime'], phase
                stages[key]['draws'] += 1
                timing[key]['draws'] += 1
                record_latency(timing[key], durations[key], row, treatment, phase, clock, treatment['repair'],
                               treatment['budget'])
                record_screen(stages[key], effects[key], row, treatment, control, phase, clock, treatment['repair'])
        if identities:
            raise ValueError('the signed shard omitted registered draws')
    output.mkdir(parents=True, exist_ok=True)
    for name, counts, samples, summarize in (
            ('stages.csv', stages, effects, mean), ('latency.csv', timing, durations, median)):
        output_rows = []
        for key, values in sorted(counts.items()):
            family, regime, phase = key
            summary = {label: summarize(items) for label, items in samples[key].items()}
            output_rows.append(dict(family=family, regime=regime, phase=phase, **values, **summary))
        write_csv(output / name, output_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.output)
