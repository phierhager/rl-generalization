"""Score a frozen inventory offer alongside the existing live state learner."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import live_checked_state_scope_runner as previous
from wide_transfer.panel import REGIMES

CONTROL, RAW, PRIMARY = ARMS = previous.PRIMARY, 'inventory_raw_reassigned', 'inventory_scope_reassigned'
NAMESPACE = 'held-out-live-checked-inventory-scope'
ENGINEERING, SHARDS = 2321899, 8
DRAWS = tuple(range(2321900, 2322412))
harness, replicated = previous.harness, previous.replicated


def evaluate_case(panel_name, identity):
    panel = import_module(panel_name)
    header, traces = None, {}
    for arm in ARMS:
        implementation = 'prior' if arm == CONTROL else arm
        current, traces[arm] = inventory.collect(panel, identity, implementation, NAMESPACE)
        if header is not None and current != header:
            raise ValueError('compare inventory offers at the same edit, scope, and assessment clocks')
        header = current
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=RAW, PRIMARY=PRIMARY),
          patch.object(replicated.prior.disclosed, 'CONTROL', CONTROL)):
        ordinary = replicated.cell(panel, rows, arm)
    floor = panel.FAMILIES[ordinary['family']].baseline
    fits = nominations = fresh = carried = 0
    for row in rows:
        trace = row['arms'][arm]
        fits += sum(bool(offer['inventory_fit']) for offer in trace.get('inventory_offers', ()))
        nominated = {event['start'] for event in trace.get('binding_events', ()) if event.get('inventory_nominated')}
        nominations += len(nominated)
        if not nominated or not trace['scores']['final']['active']:
            continue
        approved = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                       key=lambda trial: trial['finish'])
        if approved['start'] in nominated:
            status = freshness.stages(row, trace, floor, 'final')
            fresh += status == 'fresh_approval' and bool(approved['repair_challenges'])
            carried += status == 'carried_checked'
    return dict(ordinary, inventory_fits=fits, inventory_nominations=nominations,
                inventory_final_fresh_checked=fresh, inventory_final_carried_checked=carried)


def verdict(panel, cells):
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=RAW, PRIMARY=PRIMARY),
          patch.object(replicated.prior.disclosed, 'CONTROL', CONTROL)):
        result = replicated.verdict(panel, cells)
    nominated = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                 and panel.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row for row in nominated
                 if min(row[f'{clock}_{contrast}'] for clock in ('sampled', 'final')
                        for contrast in ('lift', 'lift_vs_grouped')) >= .05
                 and row['inventory_final_fresh_checked'] + row['inventory_final_carried_checked'] >= .10*row['draws']]
    result['supported'] = sorted(row['family'] for row in supported)
    result['inventory_over_prior'] = sorted(row['family'] for row in nominated
                                            if min(row['sampled_lift'], row['final_lift']) >= .05
                                            and row['inventory_final_fresh_checked'] + row['inventory_final_carried_checked']
                                            >= .10*row['draws'])
    result['gates']['transfer'] = len(supported) >= 2
    result['transfer_joint_80'] = sum(row['sampled_joint_80'] and row['final_joint_80'] for row in supported)
    result['transfer_joint_90'] = sum(row['sampled_joint_90'] and row['final_joint_90'] for row in supported)
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES}, ARMS=ARMS,
                            matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
