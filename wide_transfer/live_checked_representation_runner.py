"""Score checked representation acquisition with the original live evidence budget."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_checked_representation_portfolio_development as learner
from wide_transfer import live_report_group_runner as previous


CONTROL, NUMERIC, PRIMARY = ARMS = learner.CONTROL, learner.numeric.PROMOTED, learner.PORTFOLIO
NAMESPACE = 'held-out-live-checked-representation-acquisition'
SHARDS, ENGINEERING = 8, 2312999
DRAWS = tuple(range(2313000, 2314024))
PHASES = 'early', 'sampled', 'final'
LATE = PHASES[1:]
ROUTES = {'promoted': ('promoted_fitted', 'promoted_nominated'), 'program': ('block_offered', 'block_nomination')}
harness, LIFT = previous.harness, previous.LIFT


def evaluate_case(module, identity):
    panel = import_module(module)
    header, control = learner.collect(panel, identity, CONTROL, namespace=NAMESPACE)
    traces = {CONTROL: control}
    for arm, method in ((NUMERIC, learner.numeric.Attempt), (PRIMARY, learner.Attempt)):
        matched, traces[arm] = learner.collect(panel, identity, arm, method=method, namespace=NAMESPACE)
        if matched != header:
            raise ValueError('arms must share protected scope, concealed edits and score clocks')
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, PRIMARY=PRIMARY, CONTROL=CONTROL, GROUPED=NUMERIC):
        result = previous.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    for route, (fitted, nominated) in ROUTES.items():
        for phase in PHASES:
            result[f'{route}_approved_{phase}'] = 0
        result[f'{route}_fit_histories'] = 0
        result[f'{route}_nominated'] = 0
        for row in rows:
            trace = row['arms'][arm]
            events = [event for event in trace['binding_events'] if event['start'] >= row['switch']]
            result[f'{route}_fit_histories'] += any(event.get(fitted) for event in events)
            starts = {event['start'] for event in events if event.get(nominated)}
            result[f'{route}_nominated'] += bool(starts)
            finishes = [trial['finish'] for trial in trace['trials'] if trial['start'] in starts and trial['approval']
                        and trial['repair_challenges']]
            for phase in PHASES:
                result[f'{route}_approved_{phase}'] += any(finish <= row['clocks'][phase] for finish in finishes)
    return result


def verdict(panel, cells):
    with patch.multiple(previous, ARMS=ARMS, PRIMARY=PRIMARY, CONTROL=CONTROL, GROUPED=NUMERIC):
        result = previous.verdict(panel, cells)
    by_key = {(row['family'], row['law'], row['arm']): row for row in cells}
    numeric, programs = [], []
    for family, law in panel.NOMINATIONS.items():
        single = by_key[family, law, NUMERIC]
        combined = by_key[family, law, PRIMARY]
        numeric_lift = min(single[f'{phase}_lift'] for phase in LATE)
        if (numeric_lift >= LIFT
                and min(combined[f'{phase}_lift'] for phase in LATE) >= LIFT
                and min(combined[f'{phase}_lift_vs_grouped'] for phase in LATE) >= -LIFT
                and combined['promoted_approved_final'] >= .10 * combined['draws']
                and single['promoted_approved_final'] >= .10 * single['draws']):
            numeric.append(family)
        if (min(combined[f'{phase}_lift'] for phase in LATE) >= LIFT
                and min(combined[f'{phase}_lift_vs_grouped'] for phase in LATE) >= LIFT
                and combined['program_approved_final'] >= .10 * combined['draws']):
            programs.append(family)
    result.update(supported=sorted(set(numeric) | set(programs)), numeric_support=sorted(numeric),
                  program_support=sorted(programs))
    result['gates']['transfer'] = bool(numeric and programs and any(a != b for a in numeric for b in programs))
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trials = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                             ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trials, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
