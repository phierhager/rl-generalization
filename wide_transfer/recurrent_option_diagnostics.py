"""Explain recurrent qualification gaps from the complete signed outcome roster."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import recurrent_option_panel as design, recurrent_option_study as study
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.triggered_audit_transfer import PHASES


def stage(clock, live, launches, receipt):
    attempts = receipt['attempts']
    if live:
        index = launches[bisect_right([item[0] for item in launches], clock) - 1][1]
        approval = attempts[index]
        return approval['proposed'].split('-')[0], approval['kind']
    pending = next((item for item in attempts if item['start'] <= clock < item['finish']), None)
    if pending is not None:
        point = 'fitting' if clock < pending['audit']['start'] else 'auditing'
        return point, pending['kind']
    completed = [item for item in attempts if item['finish'] <= clock]
    audit_clock = completed[-1]['finish'] if completed else -1
    alarm = next(((time, cause) for time, cause in reversed(receipt['alarms']) if time <= clock), None)
    if alarm is not None and alarm[0] >= audit_clock:
        return 'withdrawn', alarm[1]
    if completed:
        return ('expired', completed[-1]['kind']) if completed[-1]['approved'] else ('failed', completed[-1]['audit']['status'])
    return 'waiting', 'initial'


def loss_counts(receipt, switch, cutoff, floor):
    launches, timeline = receipt['service'], receipt['timeline']
    clocks = [item[0] for item in launches]
    losses = Counter()
    for start, finish, _, offered, value, _ in receipt['monitored']:
        if finish > cutoff:
            break
        if value >= floor:
            continue
        index = bisect_right(clocks, start) - 1
        if index < 0 or live_at(timeline, start) is None:
            raise ValueError('a raw service loss must have a preceding live lease')
        stage = receipt['attempts'][launches[index][1]]['kind']
        period = 'before_edit' if finish < switch else stage
        losses[f'raw_{period}'] += 1
        losses[f'operational_{period}'] += offered
    return losses


def audit_charge(audit, monitored):
    start, finish = audit['start'], audit['finish']
    service = sum(end-begin for begin, _, end, *_ in monitored if start <= begin < finish)
    charge = finish-start-service
    recorded = (sum(sample[2] for sample in audit['pressure']) + sum(sample[1] for sample in audit['ordinary'])
                if 'pressure' in audit else None)
    if charge < 0 or recorded is not None and charge != recorded:
        raise ValueError('renewal charge must exclude the completed service pairs it interleaved')
    return charge


def case(row):
    primary = row['arms'][study.ARMS[-1]]
    receipt, comparator = primary['receipt'], row['arms'][study.ARMS[0]]
    baseline = row['baseline']['value']
    width = row['ceiling'] - baseline
    for phase, clock in zip(PHASES, row['clocks'], strict=True):
        outcome = primary['scores'][phase]
        before = live_at(primary['timeline'], row['switch'] - 1) is not None
        status, detail = stage(clock, outcome['active'], receipt['service'], receipt)
        offered = (outcome['offered_value'] - baseline) / width
        other_offered = (comparator['scores'][phase]['offered_value'] - baseline) / width
        observed = (outcome['guarded']['value'] - baseline) / width
        no_lease = 0. if outcome['active'] else OPERATIONAL
        gain_gap = OPERATIONAL - no_lease - offered
        if not isclose(gain_gap, OPERATIONAL * (1. - observed) if outcome['active'] else 0., abs_tol=1e-12):
            raise ValueError('the offered gain must decompose into assignment, availability, and quality')
        loss = loss_counts(receipt, row['switch'], clock, baseline)
        fits = [item for item in receipt['attempts'] if item['finish'] <= clock]
        pairs = receipt['monitored']
        completed = [(offered, raw) for _, finish, _, offered, raw, _ in pairs if finish <= clock]
        service_gain = sum(raw-baseline for offered, raw in completed if offered)
        yield dict(family=row['family'], law=row['regime'], draw=row['draw'], phase=phase, status=status, detail=detail,
                   comparator_active=comparator['scores'][phase]['active'], active=outcome['active'], before_edit=before,
                   offered=offered, comparator_offered=other_offered, assignment_gap=1.-OPERATIONAL, availability_gap=no_lease,
                   quality_gap=gain_gap, observed=observed,
                   initial_approved=any(item['kind'] == 'initial' and item['approved'] for item in fits),
                   repaired=any(item['kind'] == 'repair' and item['approved'] for item in fits),
                   renewals=sum(item['kind'] in ('renewal', 'overlapping_renewal') and item['approved'] for item in fits),
                   mean_changed=outcome['guarded']['changed'],
                   fit_interactions=sum(item['audit']['start']-item['start'] for item in fits),
                   audit_interactions=sum(audit_charge(item['audit'], pairs) for item in fits),
                   service_interactions=sum(min(clock, end)-begin for begin, _, end, *_ in pairs if begin < clock),
                   service_requests=len(completed), operational_requests=sum(offered for offered, _ in completed),
                   realized_raw_gain=service_gain,
                   oracle_gain_units_per_1000_interactions=1000*service_gain / (clock * width),
                   **loss)


def evaluate(task):
    return [record for row in registered_cases(design, study.ARMS, *task) for record in case(row)]


def report(cache, output, workers):
    archives = read_json(cache)
    jobs = study.matrix(design)['include']
    work = [(item['family'], item['shard'], archives[f'recurrent-option-shard-{item["family"]}-{item["shard"]}'])
            for item in jobs if design.FAMILIES[item['family']].qualified]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for result in pool.map(evaluate, work) for row in result]
    groups = defaultdict(list)
    for record in records:
        groups[record['family'], record['law'], record['phase']].append(record)
    status_rows, cells = [], []
    for (family, law, phase), draws in sorted(groups.items()):
        if sorted(row['draw'] for row in draws) != list(design.DRAWS):
            raise ValueError('the diagnostic requires the entire sealed roster')
        counts = Counter((row['status'], row['detail']) for row in draws)
        status_rows.extend(dict(family=family, law=law, phase=phase, status=status, detail=detail, draws=count)
                           for (status, detail), count in sorted(counts.items()))
        metrics = ('offered', 'comparator_offered', 'assignment_gap', 'availability_gap', 'quality_gap',
                   'mean_changed', 'fit_interactions', 'audit_interactions', 'service_interactions',
                   'realized_raw_gain', 'oracle_gain_units_per_1000_interactions')
        counts = ('active', 'comparator_active', 'before_edit', 'initial_approved', 'repaired', 'renewals',
                  'service_requests', 'operational_requests')
        harms = (f'{role}_{stage}' for role in ('raw', 'operational')
                 for stage in ('before_edit', 'initial', 'repair', 'renewal', 'overlapping_renewal'))
        cells.append(dict(family=family, law=law, phase=phase, draws=len(draws),
                          **{name: mean(row[name] for row in draws) for name in metrics},
                          **{name: sum(row.get(name, 0) for row in draws) for name in (*counts, *harms)}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', status_rows)
    write_csv(output / 'gain-and-harm.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=3, type=int)
    report(**vars(parser.parse_args()))
