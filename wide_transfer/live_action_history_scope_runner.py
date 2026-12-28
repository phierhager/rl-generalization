"""Use executed-action features in the existing live protected history offer."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import action_history_return_fit as memory
from wide_transfer import live_replicated_scope_runner as prior
from wide_transfer import local_scope_action_history as development
from wide_transfer.local_scope_replicated_reading_support import expanded_capacity


CONTROL, READING, PRIMARY = ARMS = prior.CONTROL, prior.PRIMARY, 'executed_action_history'
SHARDS, ENGINEERING = prior.SHARDS, 2319299
DRAWS = tuple(range(2319300, 2320324))
NAMESPACE = 'held-out-live-executed-action-history'
learner, harness = prior.learner, prior.harness


class ActionCandidate(learner.Candidate):
    def __init__(self, features, weights, commands, reference, local):
        if isinstance(features, learner.model.PublicFeatures):
            # Restoring an approved rule reconstructs the same frozen action features.
            features = memory.ActionFeatures(features, commands)
        if weights.shape != (features.features(features.start(0)).size, len(commands)):
            raise ValueError('the restored public vocabulary and command interface must match the fit')
        actor = memory.ActionHistoryPolicy(features, weights, commands, reference.fallback, learner.model.HISTORY)
        learner.verified_guard.Guard.__init__(self, actor, reference, features.labels, local)


def collect(panel, identity, arm):
    with patch.object(learner, 'panel', panel):
        if arm == CONTROL:
            return learner.collect(identity, CONTROL, NAMESPACE)

        expanded = []
        use_memory = arm == PRIMARY
        capacity = development.action_capacity if use_memory else expanded_capacity
        actor = ActionCandidate if use_memory else learner.Candidate

        def fit(data, commands, task, law, horizon, vocabulary, *, labels):
            features, weights = capacity(data, commands, task, law, horizon, vocabulary, labels=labels)
            expanded.append(dict(retained=len(features.labels), added=max(0, len(features.labels) - vocabulary)))
            return features, weights

        with (patch.object(learner, 'Candidate', actor),
              patch.object(learner.verified_guard.prior, 'capacity', fit)):
            header, trace = learner.collect(identity, prior.FIXED, NAMESPACE)
        if expanded:
            trace['replicated_offers'] = expanded
        return header, trace


def evaluate_case(name, identity):
    panel = import_module(name)
    header, traces = None, {}
    for arm in ARMS:
        observed, trace = collect(panel, identity, arm)
        if header is not None and observed != header:
            raise ValueError('the live comparison requires matched edits, scope and operating clocks')
        header, traces[arm] = observed, trace
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(prior, ARMS=ARMS, FIXED=READING, PRIMARY=PRIMARY):
        result = prior.cell(panel, rows, arm)
    if arm == PRIMARY:
        events = [event for row in rows for event in row['arms'][arm].get('binding_events', ())]
        result['action_history_nominations'] = sum(bool(event.get('wider_nomination')) for event in events)
    else:
        result['action_history_nominations'] = 0
    return result


def verdict(panel, cells):
    with patch.multiple(prior, ARMS=ARMS, FIXED=READING, PRIMARY=PRIMARY):
        return prior.verdict(panel, cells)


def registration(panel):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
