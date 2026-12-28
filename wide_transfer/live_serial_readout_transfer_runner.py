"""Score the frozen serial option against the prior inventory portfolio."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_inventory_scope_transfer_runner as earlier
from wide_transfer import live_serial_readout_development as live
from wide_transfer.panel import REGIMES


CONTROL, PRIMARY = ARMS = live.CONTROL, live.PRIMARY
ENGINEERING, SHARDS = 2323799, 8
DRAWS = tuple(range(2323800, 2324312))
NAMESPACE = 'held-out-live-checked-serial-readout'
LATE = 'sampled', 'final'
harness, replicated = earlier.harness, earlier.replicated


def evaluate_case(module, identity):
    panel = import_module(module)
    header, traces = None, {}
    with patch.multiple(live, panel=panel, NAMESPACE=NAMESPACE):
        for arm in ARMS:
            current, traces[arm] = live.collect(identity, arm)
            if header is not None and header != current:
                raise ValueError('both portfolios must see the same registered experiment')
            header = current
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    if rows[0]['family'] == panel.REFUSAL:
        rows = [dict(row, arms={name: {key: value for key, value in trace.items()
                                     if key != 'inventory_offers' or value != []}
                                for name, trace in row['arms'].items()}) for row in rows]
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=CONTROL, PRIMARY=PRIMARY),
          patch.object(replicated.prior.disclosed, 'CONTROL', CONTROL)):
        base = replicated.cell(panel, rows, arm)
    if base['family'] == panel.REFUSAL:
        return base
    floor = panel.FAMILIES[base['family']].baseline
    layouts = offers = nominated = fresh = verified = 0
    for row in rows:
        trace = row['arms'][arm]
        events = trace['binding_events']
        layouts += sum(bool(event.get('serial_layout')) for event in events)
        offers += sum(bool(event.get('serial_offered')) for event in events)
        starts = {event['start'] for event in events if event.get('serial_nominated')}
        nominated += len(starts)
        if not starts or not trace['scores']['final']['active']:
            continue
        latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                     key=lambda tape: tape['finish'])
        if latest['start'] in starts:
            outcome = freshness.stages(row, trace, floor, 'final')
            fresh += outcome == 'fresh_approval' and bool(latest['repair_challenges'])
            verified += outcome == 'carried_checked'
    return dict(base, serial_layouts=layouts, serial_offers=offers, serial_nominations=nominated,
                serial_final_fresh=fresh, serial_final_renewed=verified)


def verdict(panel, cells):
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=CONTROL, PRIMARY=PRIMARY),
          patch.object(replicated.prior.disclosed, 'CONTROL', CONTROL)):
        result = replicated.verdict(panel, cells)
    nominated = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                 and panel.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row for row in nominated if min(row[f'{phase}_lift'] for phase in LATE) >= .05
                 and row['serial_final_fresh'] + row['serial_final_renewed'] >= .10 * row['draws']]
    result['supported'] = sorted(row['family'] for row in supported)
    result['gates']['transfer'] = len(supported) >= 2
    result['transfer_joint_80'] = sum(all(row[f'{phase}_joint_80'] for phase in LATE) for row in supported)
    result['transfer_joint_90'] = sum(all(row[f'{phase}_joint_90'] for phase in LATE) for row in supported)
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
