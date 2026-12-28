"""Score frozen fixed and adaptive event-order queries on later-selected live families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_event_order_development as learner
from wide_transfer import live_report_group_runner as prior


CONTROL, FIXED, PRIMARY = ARMS = learner.ARMS
NAMESPACE = 'held-out-live-ordered-binding-certificate'
SHARDS, ENGINEERING = 8, 2295997
DRAWS = tuple(range(2296000, 2297024))
TAIL, PHASES, metric, harness = prior.TAIL, prior.PHASES, prior.metric, prior.harness


def evaluate_case(module, identity):
    return learner.compare(import_module(module), identity, NAMESPACE)


def cell(design, rows, arm):
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=FIXED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    offered = early = final = backed_early = backed_final = 0
    before_fits = after_fits = queries = contradicted = 0
    for row in rows:
        trace = row['arms'][arm]
        ordered_events = [event for event in trace['binding_events'] if event.get('ordered')]
        before_fits += sum(event['start'] < row['switch'] for event in ordered_events)
        later = [event for event in ordered_events if event['start'] >= row['switch']]
        after_fits += len(later)
        queries += sum(event['ordered_queries'] for event in later)
        contradicted += sum(event['ordered_survivors']==0 for event in later)
        starts = {event['start'] for event in later if event['accepted'] and event['mode']=='group_ordered'}
        approved = [trial for trial in trace['trials'] if trial['approval'] and trial['route']==learner.live.TAG]
        introduced = [trial['finish'] for trial in approved if trial['start'] in starts]
        supported = learner.backed_starts(later)
        checked_evidence = [trial['finish'] for trial in approved if trial['start'] in supported]
        backed_early += any(at <= row['clocks']['early'] for at in checked_evidence)
        backed_final += any(at <= row['clocks']['final'] for at in checked_evidence)
        offered += bool(starts)
        early += any(at <= row['clocks']['early'] for at in introduced)
        final += any(at <= row['clocks']['final'] for at in introduced)
    return dict(result, ordered_preedit_fits=before_fits, ordered_postedit_fits=after_fits, ordered_postedit_queries=queries,
                ordered_classes_exhausted=contradicted, ordered_offered=offered, ordered_approved_by_early=early,
                ordered_approved_by_final=final,
                event_backed_approved_by_early=backed_early, event_backed_approved_by_final=backed_final)


def verdict(design, cells):
    ordered = [dict(row, group_approved_by_final=row.get('event_backed_approved_by_final', 0)) for row in cells]
    with patch.multiple(prior, CONTROL=CONTROL, GROUPED=FIXED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = prior.verdict(design, ordered)
    adaptive_support = [
        row['family'] for row in cells
        if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
        and row['law'] == design.NOMINATIONS[row['family']]
        and min(row[f'{phase}_lift_vs_grouped'] for phase in ('sampled', 'final')) >= prior.LIFT
        and row['event_backed_approved_by_final'] >= .10 * row['draws']
    ]
    gates = dict(result['gates'], adaptive_query_lift=bool(adaptive_support))
    return dict(result, gates=gates, passed=all(gates.values()), adaptive_support=adaptive_support)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
