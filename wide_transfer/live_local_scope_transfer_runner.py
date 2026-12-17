"""Run the budget-matched local-reference learner on a supplied external panel."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_local_history_scope_study as disclosed
from wide_transfer.panel import REGIMES


CONTROL, WIDE, PRIMARY = ARMS = disclosed.ARMS
LATE, SHARDS = disclosed.LATE, disclosed.SHARDS
harness, prior = disclosed.harness, disclosed.previous
NAMESPACE = 'held-out-live-local-reference-scope'
ENGINEERING = 2315599
DRAWS = tuple(range(2315600, 2316624))


def evaluate_case(name, identity):
    panel = import_module(name)
    with (patch.object(disclosed.learner, 'panel', panel),
          patch.object(disclosed, 'NAMESPACE', NAMESPACE)):
        return disclosed.evaluate_case(name, identity)


def cell(panel, rows, arm):
    with patch.object(disclosed, 'panel', panel):
        result = disclosed.cell(rows, arm)
    if result['family'] == panel.REFUSAL:
        return result

    fresh, carried, unresolved = 0, 0, 0
    floor = panel.FAMILIES[result['family']].baseline
    for row in rows:
        trace = row['arms'][arm]
        if not trace['scores']['final']['active']:
            continue
        admission = max((trial for trial in trace['trials']
                         if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                        key=lambda trial: trial['finish'])
        if not any(event.get('wider_nomination') and event['start'] == admission['start']
                   for event in trace['binding_events']):
            continue
        stage = freshness.stages(row, trace, floor, 'final')
        if stage == 'fresh_approval' and admission['repair_challenges']:
            fresh += 1
        elif stage == 'carried_checked':
            carried += 1
        else:
            unresolved += 1
    return dict(result, wider_final_fresh_checked=fresh, wider_final_carried_checked=carried,
                wider_final_without_postedit_check=unresolved)


def verdict(panel, cells):
    with patch.multiple(prior, ARMS=ARMS, CONTROL=CONTROL, GROUPED=WIDE, PRIMARY=PRIMARY):
        result = prior.verdict(panel, cells)
    nominated = [row for row in cells
                 if row['arm'] == PRIMARY and row['law'] in REGIMES
                 and row['law'] == panel.NOMINATIONS.get(row['family'])]
    supported = [row for row in nominated
                 if all(row[f'{phase}_{lift}'] >= prior.LIFT
                        for phase in LATE for lift in ('lift', 'lift_vs_grouped'))
                 and row['wider_final_fresh_checked'] + row['wider_final_carried_checked'] >= .10 * row['draws']]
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
