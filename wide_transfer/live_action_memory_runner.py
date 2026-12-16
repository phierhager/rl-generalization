"""Score frozen field transfer of action memory and certificate-guided query ordering."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_action_memory_development as learner
from wide_transfer import live_frame_memory_runner as prior
from wide_transfer.panel import REGIMES


CONTROL, GROUPED, PRIMARY = ARMS = learner.ARMS
NAMESPACE = 'held-out-live-certified-frame-policy-transport'
SHARDS, ENGINEERING = 8, 2299499
DRAWS = tuple(range(2299500, 2300524))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.compare(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result

    counts = dict(prior_fits=0, prior_queries=0, prior_approved_by_early=0, prior_approved_by_final=0,
                  prior_checked_by_final=0, guided_approved_by_final=0)
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        edited = [fit for fit in trace['binding_events'] if fit['start']>=switch and fit.get('prior_queries')]
        counts['prior_fits'] += len(edited)
        counts['prior_queries'] += sum(fit['prior_queries'] for fit in edited)
        fitted = {fit['start']: fit for fit in edited if fit['accepted']}
        repairs = [trial for trial in trace['trials']
                   if trial['approval'] and trial['route']==learner.live.TAG and trial['start'] in fitted]
        for phase in ('early', 'final'):
            counts[f'prior_approved_by_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in repairs)
        at_cutoff = [trial for trial in repairs if trial['finish'] <= row['clocks']['final']]
        counts['prior_checked_by_final'] += any(trial['repair_challenges'] for trial in at_cutoff)
        counts['guided_approved_by_final'] += any(fitted[trial['start']]['guided_nomination'] for trial in at_cutoff)
    return dict(result, **counts)


def verdict(design, cells):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        report = prior.verdict(design, cells)
    nominations = [row for row in cells if row['arm']==PRIMARY and row['law'] in REGIMES
                   and design.NOMINATIONS.get(row['family'])==row['law']]
    supported = [row['family'] for row in nominations
                 if min(row['sampled_lift_vs_grouped'],row['final_lift_vs_grouped']) >= .05
                 and row['prior_checked_by_final'] >= .10*row['draws']]
    report['gates']['transport_over_fresh'] = len(supported)>=2
    report['transport_supported'] = supported
    report['passed'] &= report['gates']['transport_over_fresh']
    return report


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
