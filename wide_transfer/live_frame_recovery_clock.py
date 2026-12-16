"""Separate acquisition, certification and waiting under the frozen early clock."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_frame_memory_external as design
from wide_transfer import live_terminal_repair_study as timing
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer.live_admission_clock_cost import entry_cost
from wide_transfer.live_frame_memory_development import framed_starts, live, previous
from wide_transfer.live_frame_memory_external_tasks import DISPATCH, SYNDROME


def early_fraction(delay):
    first, last = timing.EARLY
    return max(0, last-max(first, delay)+1) / (last-first+1)


def capacity():
    for family in (DISPATCH, SYNDROME):
        entry = entry_cost(design, family)
        world = design.Episodes(family, 'stationary', 0, f'early-frame-pipeline:{family}')
        try:
            stress = (len(world.pressure_capability().catalogue.names)-1)*pressure.REPAIR_CHALLENGES
        finally:
            world.close()
        shared = previous.ordered.SCOUT
        screen = previous.binding.SCREEN
        if previous.binding.CURRENT <= shared:
            raise ValueError('the registered repair budget must leave room for queries after scouting')
        fixed = screen + stress + entry['pressure_trials'] + entry['ordinary_ceiling_trials']
        span = entry['complete_reset_charge']
        for fitting in (previous.binding.CURRENT, shared+1, shared, 0):
            charge = (fixed+fitting)*span
            yield dict(family=family, reset_charge=span, fitting_resets=fitting, screen_resets=screen,
                       protected_pressure_resets=stress, entry_resets=fixed-screen-stress,
                       fastest_fresh_charge=charge, early_fraction_at_zero_delay=early_fraction(charge),
                       clock_support=timing.EARLY)


def attribution(verified):
    delays, totals = defaultdict(list), Counter()
    primary = design.study.PRIMARY
    for row in freshness.verified_rows(design, verified):
        family, law, switch = row['family'], row['law'], row['switch']
        if family != DISPATCH or law not in ('actions', 'dynamics', 'objective', 'observation'):
            continue
        trace = row['arms'][primary]
        early, final = (row['clocks'][phase] for phase in ('early','final'))
        totals[law] += 1
        backed = framed_starts(trace['binding_events'])
        candidates = [trial for trial in trace['trials'] if trial['approval'] and trial['route']==live.TAG
                      and trial['start']>=switch and trial['start'] in backed and trial['finish']<=final]
        if not candidates:
            continue
        trial = min(candidates, key=lambda record: record['finish'])
        if trial['finish'] - trial['start'] != trial['fit_charge'] + trial['audit_charge']:
            raise ValueError('every repair interaction must be accounted for')
        delays[law].append(dict(available_at_clock=trial['finish']<=early,
                                available_without_wait=trial['finish']-trial['start']<=early-switch,
                                wait=trial['start']-switch, fit=trial['fit_charge'], audit=trial['audit_charge']))
    cells = {(row['family'], row['law']): row for row in read_csv(verified/'report'/'cells.csv') if row['arm']==primary}
    for law, rows in sorted(delays.items()):
        registered = cells[DISPATCH, law]
        active = sum(row['available_at_clock'] for row in rows)
        if (active != int(registered['framed_approved_by_early'])
                or len(rows) != int(registered['framed_approved_by_final'])
                or totals[law] != int(registered['draws'])):
            raise ValueError('clock attribution must reproduce the original dispatch approvals')
        yield dict(family=DISPATCH, law=law, draws=totals[law], final_approvals=len(rows), early_approvals=active,
                   early_if_wait_zero=sum(row['available_without_wait'] for row in rows),
                   wait=mean(row['wait'] for row in rows), fit=mean(row['fit'] for row in rows),
                   audit=mean(row['audit'] for row in rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'capacity.csv', list(capacity()))
    write_csv(args.output/'attribution.csv', list(attribution(args.verified_report)))
