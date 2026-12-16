"""Score live recipe transfer with matched scouting and independent pressure checks."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_additive_recipe_engineering as learner
from wide_transfer import live_action_memory_runner as prior
from wide_transfer import live_frame_memory_runner as frame_scorer
from wide_transfer.panel import REGIMES


CONTROL, GROUPED, PRIMARY = ARMS = learner.ARMS
NAMESPACE = 'held-out-live-checked-additive-recipe'
SHARDS, ENGINEERING = 8, 2300999
DRAWS = tuple(range(2301000, 2302024))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.compare(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result

    counts = dict(recipe_initial_nominations=0, recipe_edit_nominations=0, recipe_initial_approvals=0,
                  recipe_fresh_by_early=0, recipe_fresh_by_sampled=0, recipe_fresh_by_final=0,
                  recipe_checked_fresh_by_final=0)
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        nominated = {fit['start'] for fit in trace['binding_events'] if fit.get('recipe_nomination') and fit['accepted']}
        counts['recipe_initial_nominations'] += any(start < switch for start in nominated)
        counts['recipe_edit_nominations'] += any(start >= switch for start in nominated)
        accepted = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == learner.live.TAG
                    and trial['start'] in nominated]
        counts['recipe_initial_approvals'] += any(trial['finish'] < switch for trial in accepted)
        fresh = [trial for trial in accepted if trial['start'] >= switch]
        for phase in ('early', 'sampled', 'final'):
            counts[f'recipe_fresh_by_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in fresh)
        counts['recipe_checked_fresh_by_final'] += any(trial['finish'] <= row['clocks']['final'] and trial['repair_challenges']
                                                       for trial in fresh)
    return dict(result, **counts)


def verdict(design, cells):
    with patch.multiple(frame_scorer, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = frame_scorer.verdict(design, cells)
    nominations = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                   and design.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row['family'] for row in nominations
                 if min(row['sampled_lift_vs_grouped'], row['final_lift_vs_grouped']) >= 0.05
                 and row['recipe_checked_fresh_by_final'] >= 0.10 * row['draws']]
    result['gates']['recipe_over_independent_scouting'] = len(supported) >= 2
    result['recipe_supported'] = supported
    result['passed'] &= result['gates']['recipe_over_independent_scouting']
    return result


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
