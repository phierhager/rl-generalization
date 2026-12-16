"""Score a frozen targeted scout against the identical independent-scout service."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_additive_recipe_runner as prior
from wide_transfer import live_recipe_probe_excitation_development as learner
from wide_transfer.panel import REGIMES


CONTROL, PRIMARY = ARMS = learner.BASE, learner.BURSTS
NAMESPACE = 'held-out-live-recipe-excitation'
SHARDS, ENGINEERING = 8, 2302999
DRAWS = tuple(range(2303000, 2304024))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.paired(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=CONTROL, PRIMARY=PRIMARY, ARMS=ARMS):
        report = prior.cell(design, rows, arm)
    if report['family'] == design.REFUSAL:
        return report

    counts = dict(targeted_opportunity=0, targeted_histories=0, bursts=0,
                  fresh_targeted_early=0, fresh_targeted_sampled=0, fresh_targeted_final=0)
    for row in rows:
        trace = row['arms'][arm]
        current = [event for event in trace.get('recipe_excitation', ()) if event['start'] >= row['switch']]
        counts['targeted_opportunity'] += any(event['eligible'] for event in current)
        burst_times = {event['start'] for event in current if event['bursts']}
        counts['targeted_histories'] += bool(burst_times)
        counts['bursts'] += sum(event['bursts'] for event in current)
        recipes = {event['start'] for event in trace['binding_events']
                   if event.get('recipe_nomination') and event['accepted']}
        accepted = [trial['finish'] for trial in trace['trials']
                    if trial['approval'] and trial['repair_challenges'] and trial['start'] in burst_times & recipes
                    and trial['route'] == learner.service.live.TAG]
        for phase in ('early', 'sampled', 'final'):
            counts[f'fresh_targeted_{phase}'] += any(finish <= row['clocks'][phase] for finish in accepted)
    return dict(report, **counts)


def verdict(design, cells):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=CONTROL, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.verdict(design, cells)
    nominees = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                and design.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row['family'] for row in nominees if min(row['sampled_lift'], row['final_lift']) >= .05
                 and row['fresh_targeted_final'] >= .10 * row['draws']]
    del result['gates']['recipe_over_independent_scouting'], result['recipe_supported']
    result['gates']['targeted_excitation'] = len(supported) >= 2
    result['targeted_supported'] = supported
    result['passed'] = all(result['gates'].values())
    return result


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
