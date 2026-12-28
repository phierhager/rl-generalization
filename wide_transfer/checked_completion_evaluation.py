"""Evaluate live checked completion using the existing joint qualification gates."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import cached_history_policy as cache
from wide_transfer import checked_completion_service as learner
from wide_transfer import checked_motion_reply_service as predecessor
from wide_transfer import escalated_evidence_evaluation as prior
from wide_transfer import history_conditioned_control as history


REFERENCE, COLD, WARM, PRIMARY = 'escalation_watch', 'completion_cold', 'completion_archive', 'completion_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-checked-completion'
DRAWS, ENGINEERING, SHARDS = tuple(range(2195000, 2195512)), 2194999, 6
harness, live = prior.harness, prior.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('all arms use the same validated fragment transformations')
    monitored, archived = arm in (REFERENCE, PRIMARY), arm != COLD
    runner = predecessor.run if arm == REFERENCE else learner.run
    settings = partial(runner, fast_archive=archived, rapid_archive=archived, reuse_composition=archived,
                       selective=archived, motion_watch=monitored, probe_pairs=monitored,
                       reuse_anonymous=archived, challenge_repair=True, isolate_reply_lags=monitored)
    shared = prior.prior.shared.original
    original = shared.original
    channel = original.PRIMARY if arm == REFERENCE else original.ARMS[ARMS.index(arm)]
    with patch.object(original.method, 'run', settings):
        return shared.PREVIOUS_COLLECT(design, family, law, switch, seed, channel)


def summarize(design, family, law, seed, outcomes, switch, clocks, width):
    result = prior.summarize(design, family, law, seed, outcomes, switch, clocks, width)
    for trial, attempt in zip(result['trials'], outcomes['attempts'], strict=True):
        fitted = attempt['fitted']
        trial['completion_status'] = fitted.get('completion_status')
        trial['completion_approval'] = trial['approval'] and trial['route'] == learner.completion.TAG
        trial['completion_retained'] = trial['completion_approval'] and trial['completion_status'] == 'retained'
        if trial['completion_retained']:
            trial['reused'] = True
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    original = prior.prior.shared.original
    with (patch.multiple(original, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(original.method, 'restore', learner.restore),
          patch.object(history, 'Policy', cache.CachedHistoryPolicy)):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        result = prior.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    groups = [row['arms'][arm]['trials'] for row in rows]
    result.update(completion_initial=sum(group[0]['completion_approval'] for group in groups),
                  completion_nominations=sum(trial['structured_candidate'] == learner.completion.TAG
                                              for group in groups for trial in group),
                  completion_repairs=sum(any(trial['start'] >= row['switch'] and trial['completion_approval']
                                             for trial in group[1:])
                                         for row, group in zip(rows, groups, strict=True)),
                  completion_recertifications=sum(any(trial['completion_retained'] for trial in group[1:])
                                                  for group in groups))
    result['graph_recertifications'] += result['completion_recertifications']
    return result


def verdict(design, cells):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        result = prior.verdict(design, cells)
    eligible = [row for row in cells if row['arm'] == PRIMARY and row['law'] in ('stationary','dynamics','objective','observation','actions')]
    usage = sorted({row['family'] for row in eligible if row['completion_initial'] or row['completion_repairs']})
    result['families_with_checked_completion'] = usage
    return result


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
