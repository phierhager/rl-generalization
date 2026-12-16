"""Score held-out recoding repair from protected unpaired public histories."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_report_group_runner as earlier
from wide_transfer import live_unpaired_public_chart_development as learner


CONTROL, IMMEDIATE, PRIMARY = ARMS = learner.CONTROL, 'live_unpaired_one_reply_chart', learner.CHART
NAMESPACE = 'held-out-live-unpaired-public-chart'
SHARDS, ENGINEERING = 8, 2308599
DRAWS = tuple(range(2308600, 2309624))
TAIL, LIFT, HARM = earlier.TAIL, earlier.LIFT, earlier.HARM
PHASES, metric, harness = earlier.PHASES, earlier.metric, earlier.harness


def evaluate_case(module, identity):
    design = import_module(module)
    shared, traces = None, {}
    for arm, lags in ((CONTROL, ()), (IMMEDIATE, (1,)), (PRIMARY, learner.model.LAGS)):
        header, trace = learner.collect(design, identity, arm, NAMESPACE, lags)
        if shared is not None and header != shared:
            raise ValueError('compare policies under the same edit, clocks and protection scope')
        shared = header
        traces[arm] = trace
    return dict(shared, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(earlier, CONTROL=CONTROL, GROUPED=IMMEDIATE, PRIMARY=PRIMARY, ARMS=ARMS):
        result = earlier.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    result.update(chart_verified=0, chart_nominated=0, chart_approved_early=0, chart_approved_sampled=0,
                  chart_approved_final=0, chart_retained_final=0)
    for row in rows:
        trace, change = row['arms'][arm], row['switch']
        events = [event for event in trace['binding_events'] if event['start'] >= change]
        charts = {event['start'] for event in events if event.get('chart_nomination')}
        approvals = [trial for trial in trace['trials'] if trial['approval']]
        checked = [trial for trial in approvals if trial['start'] in charts and trial['repair_challenges']]
        result['chart_verified'] += any(event.get('chart_verified') for event in events)
        result['chart_nominated'] += bool(charts)
        for phase in ('early', 'sampled', 'final'):
            result[f'chart_approved_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in checked)
        final = [trial for trial in approvals if trial['finish'] <= row['clocks']['final']]
        result['chart_retained_final'] += bool(final and trace['scores']['final']['active'] and
                                               max(final, key=lambda trial: trial['finish']) in checked)
    return result


def verdict(panel, cells):
    inherited = [dict(row, group_approved_by_final=row.get('chart_approved_final', 0)) for row in cells]
    with patch.multiple(earlier, CONTROL=CONTROL, GROUPED=IMMEDIATE, PRIMARY=PRIMARY, ARMS=ARMS):
        result = earlier.verdict(panel, inherited)
    support = sorted(row['family'] for row in cells
                     if row['arm'] == PRIMARY and panel.NOMINATIONS.get(row['family']) == row['law']
                     and min(row[f'{phase}_lift_vs_grouped'] for phase in PHASES) >= LIFT
                     and row['chart_approved_final'] >= .10 * row['draws'])
    result['delayed_support'] = support
    result['gates']['delayed_evidence'] = bool(support)
    result['passed'] = all(result['gates'].values())
    return result


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
