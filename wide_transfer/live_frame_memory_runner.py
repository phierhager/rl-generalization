"""Frozen live frame-memory scoring before selecting external tasks."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_frame_memory_development as learner
from wide_transfer import live_report_group_runner as prior


CONTROL, GROUPED, PRIMARY = ARMS = learner.ARMS
NAMESPACE = 'held-out-live-framed-memory-and-checked-readmission'
SHARDS, ENGINEERING = 8, 2297997
DRAWS = tuple(range(2298000, 2299024))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.compare(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    counts = dict(framed_preedit_fits=0, framed_postedit_fits=0, framed_postedit_queries=0,
                  framed_approved_by_early=0, framed_approved_by_final=0, framed_offered=0,
                  checked_fresh_approvals=0, fresh_approvals=0, pressure_decline_histories=0)
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        fitting = [event for event in trace['binding_events'] if event.get('framed')]
        current = [event for event in fitting if event['start'] >= switch]
        backed = learner.framed_starts(current)
        counts['framed_preedit_fits'] += len(fitting) - len(current)
        counts['framed_postedit_fits'] += len(current)
        counts['framed_postedit_queries'] += sum(event['framed_queries'] for event in current)
        counts['framed_offered'] += bool(backed)
        accepted = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= switch]
        repairs = [trial for trial in accepted if trial['route'] == learner.live.TAG and trial['start'] in backed]
        for phase in ('early', 'final'):
            counts[f'framed_approved_by_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in repairs)
        at_cutoff = [trial for trial in accepted if trial['finish'] <= row['clocks']['final']]
        counts['fresh_approvals'] += bool(at_cutoff)
        counts['checked_fresh_approvals'] += any(trial['repair_challenges'] for trial in at_cutoff)
        counts['pressure_decline_histories'] += any(trial['failed_repair_challenge'] for trial in trace['trials'])
    return dict(result, **counts)


def verdict(design, cells):
    framed = [dict(row, group_approved_by_final=row.get('framed_approved_by_final', 0)) for row in cells]
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=GROUPED, PRIMARY=PRIMARY, ARMS=ARMS):
        return prior.verdict(design, framed)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
