"""Compare the fixed reading guard with recurrence-based support in the live service."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_local_scope_transfer_runner as prior
from wide_transfer.local_scope_replicated_reading_support import expanded_capacity


CONTROL, FIXED, PRIMARY = ARMS = prior.CONTROL, prior.PRIMARY, 'replicated_local_reference'
SHARDS, ENGINEERING = prior.SHARDS, 2317199
DRAWS = tuple(range(2317200, 2318224))
NAMESPACE = 'held-out-live-replicated-reading-support'
learner, harness = prior.disclosed.learner, prior.harness


def evaluate_case(name, identity):
    panel = import_module(name)
    header, traces = None, {}
    for arm in ARMS:
        with patch.object(learner, 'panel', panel):
            if arm == PRIMARY:
                offers = []

                def fit(data, commands, task, law, horizon, vocabulary, *, labels):
                    public, weights = expanded_capacity(data, commands, task, law, horizon, vocabulary, labels=labels)
                    offers.append(dict(retained=len(public.labels), added=max(0, len(public.labels) - vocabulary)))
                    return public, weights

                with patch.object(learner.verified_guard.prior, 'capacity', fit):
                    current, trace = learner.collect(identity, FIXED, NAMESPACE)
                if offers:
                    trace['replicated_offers'] = offers
            else:
                current, trace = learner.collect(identity, arm, NAMESPACE)
        if header is not None and current != header:
            raise ValueError('the comparison requires matched laws, edits, scope and assessment clocks')
        header, traces[arm] = current, trace
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    with (patch.multiple(prior.disclosed, ARMS=ARMS, WIDE=FIXED, PRIMARY=PRIMARY, REFUSAL=panel.REFUSAL),
          patch.multiple(prior, ARMS=ARMS, WIDE=FIXED, PRIMARY=PRIMARY)):
        result = prior.cell(panel, rows, arm)
    offers = [trace['replicated_offers'] for row in rows if (trace := row['arms'][arm]).get('replicated_offers')]
    return dict(result, replicated_fits=sum(len(history) for history in offers),
                expanded_histories=sum(any(offer['added'] for offer in history) for history in offers),
                added_readings=sum(offer['added'] for history in offers for offer in history))


def verdict(panel, cells):
    with patch.multiple(prior, ARMS=ARMS, WIDE=FIXED, PRIMARY=PRIMARY):
        return prior.verdict(panel, cells)


def registration(panel):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
