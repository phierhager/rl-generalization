"""Separate detection, fitting, auditing, and live-policy gain at fixed recovery clocks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel, history_repair_panel
from wide_transfer.context_repair import ARMS
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_repair_study import matrix as context_matrix
from wide_transfer.decision_history import METHODS
from wide_transfer.history_repair_study import matrix as history_matrix
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.scope_monitor_evaluation import timely
from wide_transfer.triggered_audit_transfer import PHASES


REGISTRATIONS = {'history': (history_repair_panel, history_matrix, METHODS),
                 'context': (context_repair_panel, context_matrix, ARMS)}


def stage(ledger, phase, clock, switch):
    repair = ledger['repair']
    active_at_edit = live_at(ledger['timeline'], switch - 1) is not None
    after_edit = repair is not None and switch <= repair['start']
    if ledger['scores'][phase]['active']:
        if after_edit and repair['approved'] and repair['finish'] <= clock:
            return 'released_repair'
        return 'incumbent_active'
    if not active_at_edit:
        return 'inactive_at_edit'
    alarmed = any(switch <= event['time'] <= clock for event in ledger['alarms'])
    if not alarmed:
        raise ValueError('an active controller retired with no recorded withdrawal')
    if not after_edit:
        budget = ledger['budget']
        if budget is not None and switch <= budget['start'] <= clock:
            if budget['status'] == 'admission_refused':
                return 'repair_reserve_unavailable'
            if budget['status'] == 'fit_exhausted':
                return 'repair_fit_exhausted' if budget['finish'] <= clock else 'repair_fitting'
        return 'repair_unavailable'
    if ledger['budget']['fit_finished'] > clock:
        return 'repair_fitting'
    if repair['finish'] > clock:
        return 'repair_in_audit'
    return 'repair_retired' if repair['approved'] else 'repair_rejected'


def examine(work):
    registration, family, shard, metadata = work
    design, _, arms = REGISTRATIONS[registration]
    results = []
    for row in registered_cases(design, arms, family, shard, metadata):
        floor, width = row['baseline']['value'], row['ceiling'] - row['baseline']['value']
        switch = row['switch']
        for arm, ledger in row['arms'].items():
            first_alarm = min((alarm['time'] for alarm in ledger['alarms'] if alarm['time'] >= switch), default=None)
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                status = stage(ledger, phase, clock, switch)
                score = ledger['scores'][phase]
                alarmed = first_alarm is not None and first_alarm <= clock
                results.append((row['regime'], phase, arm, status, (score['offered_value'] - floor) / width,
                                first_alarm - switch if alarmed else None, alarmed and timely(ledger, switch)))
    return family, results


def report(registration, cache, output, workers):
    design, matrix, _ = REGISTRATIONS[registration]
    artifacts = read_json(cache)
    tasks = [(registration, j['family'], j['shard'], artifacts[f'{registration}-repair-shard-{j["family"]}-{j["shard"]}'])
             for j in matrix(design)['include'] if design.FAMILIES[j['family']].qualified]
    stages, gains, alarms, timely_counts = defaultdict(Counter), defaultdict(lambda: defaultdict(list)), defaultdict(list), Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for family, records in pool.map(examine, tasks):
            for law, phase, arm, status, value, alarm, detected in records:
                key = family, law, phase, arm
                stages[key][status] += 1
                gains[key][status].append(value)
                if alarm is not None:
                    alarms[key].append(alarm)
                timely_counts[key] += detected
    rows = []
    by_stage = []
    for (family, law, phase, arm), counts in sorted(stages.items()):
        key = family, law, phase, arm
        draws = sum(counts.values())
        if draws != len(design.DRAWS):
            raise ValueError('the recovery timing report requires every registered draw')
        fields = dict(family=family, law=law, phase=phase, arm=arm)
        rows.append(dict(fields, draws=draws, post_change_alarms=len(alarms[key]), timely=timely_counts[key],
                         median_alarm_delay=median(alarms[key]) if alarms[key] else None, **counts))
        for status, values in sorted(gains[key].items()):
            by_stage.append(dict(fields, status=status, draws=len(values), mean_offered_oracle_share=mean(values)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'timing.csv', rows)
    write_csv(output / 'gain-by-stage.csv', by_stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True, choices=REGISTRATIONS)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
