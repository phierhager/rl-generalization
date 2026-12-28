"""Score numeric terminal-credit offers behind the inherited live release rules."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_ordinary_readout_credit_development as learner
from wide_transfer import live_recipe_excitation_runner as prior
from wide_transfer.panel import REGIMES


CONTROL, PRIMARY = ARMS = learner.ARMS
NAMESPACE = 'held-out-live-ordinary-readout-credit'
SHARDS, ENGINEERING = 8, 2304999
DRAWS = tuple(range(2305000, 2306024))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.paired(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result

    counts = dict(numeric_screened=0, numeric_candidate=0, numeric_nomination=0,
                  fresh_numeric_early=0, fresh_numeric_sampled=0, fresh_numeric_final=0)
    for row in rows:
        trace = row['arms'][arm]
        events = [event for event in trace['binding_events'] if event['start'] >= row['switch']]
        screened = [event for event in events if event.get('numeric_screen')]
        nominated = {event['start'] for event in screened if event.get('numeric_nomination') and event['accepted']}
        counts['numeric_candidate'] += any('numeric_screen' in event for event in events)
        counts['numeric_screened'] += bool(screened)
        counts['numeric_nomination'] += bool(nominated)
        released = [trial['finish'] for trial in trace['trials'] if trial['start'] in nominated
                    and trial['approval'] and trial['repair_challenges'] and trial['route'] == learner.live.TAG]
        for phase in ('early', 'sampled', 'final'):
            counts[f'fresh_numeric_{phase}'] += any(finish <= row['clocks'][phase] for finish in released)
    return dict(result, **counts)


def verdict(design, cells):
    with patch.multiple(prior, CONTROL=CONTROL, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.verdict(design, cells)
    nominees = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                and design.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row['family'] for row in nominees if min(row['sampled_lift'], row['final_lift']) >= .05
                 and row['fresh_numeric_final'] >= .10 * row['draws']]
    del result['gates']['targeted_excitation'], result['targeted_supported']
    result['gates']['transfer'] = len(supported) >= 2
    result['supported'] = supported
    result['passed'] = all(result['gates'].values())
    return result


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
