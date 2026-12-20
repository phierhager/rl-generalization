"""Score selective sensing and checked observation withdrawal on an independent panel."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_budgeted_serial_evidence_development as budget
from wide_transfer import live_inventory_scope_transfer_runner as source
from wide_transfer import live_report_group_runner as contrasts
from wide_transfer import observed_serial_scope_timing as monitor
from wide_transfer.panel import REGIMES


CONTROL, SENSING, PRIMARY = ARMS = 'reserved_serial_service', 'selective_serial_sensing', 'checked_serial_withdrawal'
ENGINEERING, SHARDS = 2329599, 8
DRAWS = tuple(range(2329600, 2330624))
NAMESPACE = 'held-out-live-selective-serial-recovery'
LATE = 'sampled', 'final'
harness, scoring, live = source.harness, source.replicated, budget.live


def collect(panel, identity, arm, namespace=NAMESPACE):
    reserve = budget.prior.reserve
    with patch.object(live, 'panel', panel), patch.object(reserve, 'NAMESPACE', namespace):
        if arm == CONTROL:
            return reserve.collect(identity, reserve.LEARNED)
        sensor = partial(budget.Attempt, short_first=True)
        sampled = monitor.watch(live.monitor, [], withdraw=arm == PRIMARY)
        with patch.multiple(live, Attempt=sensor, monitor=sampled):
            return reserve.collect(identity, reserve.LEARNED)


def evaluate_case(panel_name, identity):
    panel = import_module(panel_name)
    common, traces = None, {}
    for arm in ARMS:
        header, trace = collect(panel, identity, arm)
        if common is not None and common != header:
            raise ValueError('the three frozen arms must share the evaluation draws and interface')
        common, traces[arm] = header, trace
    return dict(common, arms=traces)


def cell(panel, rows, arm):
    if rows[0]['family'] == panel.REFUSAL:
        rows = [dict(row, arms={key: {field: value for field, value in record.items()
                                    if field != 'inventory_offers' or value != []}
                                for key, record in row['arms'].items()}) for row in rows]
    with (patch.multiple(scoring, ARMS=ARMS, CONTROL=CONTROL, FIXED=SENSING, PRIMARY=PRIMARY),
          patch.object(scoring.prior.disclosed, 'CONTROL', CONTROL)):
        result = scoring.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    with patch.object(contrasts.metric, 'GAIN_TAIL', contrasts.TAIL):
        for phase in ('early', *LATE):
            named = contrasts.metric.lift(rows, arm, CONTROL, phase)
            named_sensing = contrasts.metric.lift(rows, arm, SENSING, phase)
            if (abs(result[f'{phase}_lift'] - named) > 1.e-12
                    or abs(result[f'{phase}_lift_vs_grouped'] - named_sensing) > 1.e-12):
                raise ValueError('the paired score must use the explicitly registered comparison arms')
    counts = dict(selective_fit=0, selective_nomination=0, selective_final_fresh=0,
                  frame_alarms=0, preedit_frame_alarms=0, sensing_charge=0)
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        events = trace.get('binding_events', ())
        alarms = [time for time, cause in trace['alarms'] if cause == monitor.ALARM]
        starts = {event['start'] for event in events if event.get('directed_nomination')}
        charges = [event.get('serial_reward_evidence', {}).get('charge', 0) for event in events]
        counts['selective_fit'] += sum(charge > 0 for charge in charges)
        counts['sensing_charge'] += sum(charges)
        counts['selective_nomination'] += len(starts)
        counts['frame_alarms'] += len(alarms)
        counts['preedit_frame_alarms'] += sum(point < switch for point in alarms)
        if trace['scores']['final']['active']:
            latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                         key=lambda trial: trial['finish'])
            counts['selective_final_fresh'] += latest['start'] >= switch and latest['start'] in starts and bool(latest['repair_challenges'])
    return dict(result, **counts)


def verdict(panel, cells):
    with (patch.multiple(scoring, ARMS=ARMS, CONTROL=CONTROL, FIXED=SENSING, PRIMARY=PRIMARY),
          patch.object(scoring.prior.disclosed, 'CONTROL', CONTROL)):
        result = scoring.verdict(panel, cells)
    ordinary = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES]
    nominees = [row for row in ordinary if panel.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row for row in nominees if min(row[f'{phase}_lift'] for phase in LATE) >= .05
                 and row['selective_final_fresh'] >= .10 * row['draws']]
    result['supported'] = sorted(row['family'] for row in supported)
    result['gates']['transfer'] = len(supported) >= 2
    result['gates']['early_joint_80'] = all(row['early_joint_80'] for row in nominees)
    result['gates']['late_joint_80'] = all(all(row[f'{phase}_joint_80'] for phase in LATE) for row in ordinary)
    result['gates']['stationary_serial_scope'] = all(row['frame_alarms'] == 0 for row in ordinary
                                                   if row['law'] == 'stationary')
    result['transfer_joint_80'] = sum(all(row[f'{phase}_joint_80'] for phase in LATE) for row in supported)
    result['transfer_joint_90'] = sum(all(row[f'{phase}_joint_90'] for phase in LATE) for row in supported)
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
