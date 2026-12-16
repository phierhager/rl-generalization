"""Decompose complete signed service outcomes by role, lease, and adaptation stage."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from pathlib import Path
from statistics import mean, median

from confirmatory.study import read_json, write_csv
from wide_transfer import recurrent_service_panel as design, recurrent_service_study as study
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_option_diagnostics import audit_charge, stage
from wide_transfer.triggered_audit_transfer import PHASES


def service_losses(receipt, completed, floor, switch):
    times = [item[0] for item in receipt['service']]
    losses = Counter()
    for begin, finish, _, offered, raw, _ in completed:
        if raw >= floor:
            continue
        index = bisect_right(times, begin) - 1
        if index < 0 or live_at(receipt['timeline'], begin) is None:
            raise ValueError('each below-reference return requires a metered, live controller')
        kind = receipt['attempts'][receipt['service'][index][1]]['kind']
        period = 'pre_edit' if finish <= switch else 'spanned_edit' if begin < switch else 'post_edit'
        for category in (period, kind, 'any'):
            losses[f'raw_{category}'] += 1
            losses[f'offered_{category}'] += offered
    return losses


def case(row):
    floor = row['baseline']['value']
    width = row['ceiling'] - floor
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        operation = receipt['operation']
        service = receipt['monitored']
        launches = receipt['service']
        ordinary = receipt['ordinary_mode']
        before_edit = live_at(receipt['timeline'], row['switch']-1) is not None
        first_repair = next((time for time, attempt, _ in launches if time >= row['switch']
                             and receipt['attempts'][attempt]['kind'] == 'repair'), None)
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            score = ledger['scores'][phase]
            active = score['active']
            offered = (score['offered_value']-floor) / width
            raw_gain = (score['guarded']['value']-floor) / width
            gaps = (1-operation, operation if not active else 0., operation*(1-raw_gain) if active else 0.)
            if not isclose(sum(gaps), 1-offered, abs_tol=1e-12):
                raise ValueError('lost opportunity must match the service allocation, availability, and realized value')

            completed = [item for item in service if item[1] <= clock]
            modes = receipt['service_modes'][:len(completed)]
            protected = [(mode, item) for mode, item in zip(modes, completed, strict=True) if mode[1] != ordinary]
            losses = service_losses(receipt, completed, floor, row['switch'])
            if (losses['raw_any'] != sum(event <= clock for event in receipt['raw_losses'])
                    or losses['offered_any'] != sum(event <= clock for event in receipt['operational_losses'])):
                raise ValueError('the stage allocation must account for every raw and operational loss')
            status, reason = stage(clock, active, launches, receipt)
            attempts = [detail for detail in receipt['attempts'] if detail['finish'] <= clock]
            operational = [raw for _, _, _, exposed, raw, _ in completed if exposed]
            yield dict(family=row['family'], law=row['regime'], arm=arm, draw=row['draw'], phase=phase,
                       status=status, reason=reason, active=active, before_edit=before_edit, offered_gain=offered,
                       assignment_gap=gaps[0], availability_gap=gaps[1], quality_gap=gaps[2],
                       offered_loss=bool(losses['offered_any']),
                       first_release=launches[0][0] if launches and launches[0][0] <= clock else None,
                       repair_delay=first_repair-row['switch'] if first_repair is not None and first_repair <= clock else None,
                       initial_approved=any(a['kind'] == 'initial' and a['approved'] for a in attempts),
                       repair_attempted=any(a['kind'] == 'repair' for a in attempts),
                       repaired=any(a['kind'] == 'repair' and a['approved'] for a in attempts),
                       renewals=sum(a['kind'] in ('renewal', 'overlapping_renewal') and a['approved'] for a in attempts),
                       fit_interactions=sum(a['audit']['start']-a['start'] for a in attempts),
                       audit_interactions=sum(audit_charge(a['audit'], service) for a in attempts),
                       service_interactions=sum(min(clock, end)-begin for begin, _, end, *_ in service if begin < clock),
                       service_requests=len(completed), operational_requests=len(operational),
                       pressure_requests=len(protected), pressure_losses=sum(item[4] < floor for _, item in protected),
                       credited_return_units_per_1000=1000*sum(value-floor for value in operational)/(clock*width),
                       gain_watch=sum(time <= clock and cause == 'no_recent_gain' for time, cause in receipt['alarms']),
                       **losses)


def examine(task):
    return [metric for row in registered_cases(design, study.ARMS, *task) for metric in case(row)]


def report(cache, output, workers):
    artifacts = read_json(cache)
    tasks = [(item['family'], item['shard'], artifacts[f'recurrent-service-shard-{item["family"]}-{item["shard"]}'])
             for item in study.matrix(design)['include'] if design.FAMILIES[item['family']].qualified]
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(examine, tasks):
            for case_row in batch:
                groups[case_row['family'], case_row['law'], case_row['arm'], case_row['phase']].append(case_row)
    stage_rows, summaries = [], []
    averages = ('offered_gain', 'assignment_gap', 'availability_gap', 'quality_gap', 'fit_interactions',
                'audit_interactions', 'service_interactions', 'service_requests', 'operational_requests',
                'credited_return_units_per_1000')
    counts = ('active', 'before_edit', 'initial_approved', 'repair_attempted', 'repaired', 'renewals',
              'offered_loss', 'pressure_requests', 'pressure_losses', 'gain_watch')
    losses = tuple(f'{role}_{part}' for role in ('raw', 'offered') for part in (
        'any', 'pre_edit', 'spanned_edit', 'post_edit', 'initial', 'repair', 'renewal', 'overlapping_renewal'))
    for (family, law, arm, phase), group in sorted(groups.items()):
        if sorted(row['draw'] for row in group) != list(design.DRAWS):
            raise ValueError('the post-study diagnosis needs every original registered draw')
        key = dict(family=family, law=law, arm=arm, phase=phase)
        stages = Counter((row['status'], row['reason']) for row in group)
        stage_rows.extend(dict(key, status=status, reason=reason, draws=number)
                          for (status, reason), number in sorted(stages.items()))
        initial_times = [row['first_release'] for row in group if row['first_release'] is not None]
        delays = [row['repair_delay'] for row in group if row['repair_delay'] is not None]
        summaries.append(dict(key, draws=len(group), any_released=len(initial_times), released_repair_after_edit=len(delays),
                              median_first_release=median(initial_times) if initial_times else None,
                              median_after_edit_repair_delay=median(delays) if delays else None,
                              **{name: mean(row[name] for row in group) for name in averages},
                              **{name: sum(row.get(name, 0) for row in group) for name in (*counts, *losses)}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', stage_rows)
    write_csv(output / 'gain-and-harm.csv', summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
