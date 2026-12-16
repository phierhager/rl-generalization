"""Measure independently rechecked goal transport under common release criteria."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import decision_program_evaluation as shared
from wide_transfer import observed_dynamics_evaluation as previous
from wide_transfer import observed_dynamics_service as reference
from wide_transfer import transported_reply_service as reply


REFERENCE, COLD, WARM, PRIMARY = 'observed_watch', 'transfer_cold', 'transfer_archive', 'transfer_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-structure-transport'
DRAWS, ENGINEERING, SHARDS = tuple(range(2101000, 2101512)), 2100999, 6
harness, live = previous.harness, previous.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('all arms use checked fragment transformations')
    monitored = arm in (REFERENCE, PRIMARY)
    runner = reference.run if arm in (REFERENCE, COLD) else reply.run
    settings = partial(runner, motion_watch=monitored, probe_pairs=monitored, reuse_anonymous=arm != COLD,
                       challenge_repair=monitored, isolate_reply_lags=monitored)
    channel = shared.original.original.ARMS[ARMS.index(arm)] if arm != REFERENCE else shared.original.original.PRIMARY
    with patch.object(shared.original.original.method, 'run', settings):
        return shared.original.PREVIOUS_COLLECT(design, family, law, switch, seed, channel)


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = previous.summarize(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        transport = [record for record in attempt['fitted']['source'] if record[0].startswith('cross_readout_goal_')]
        trial['transport_checks'] = len(transport)
        trial['transport_approval'] = bool(transport and trial['approval'] and trial['reused'])
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    module = shared.original
    with (patch.multiple(module, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(module.method, 'restore', reference.restore)):
        return module.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(previous, 'ARMS_PATCH', ARMS_PATCH):
        result = previous.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        histories = [row['arms'][arm]['trials'] for row in rows]
        result['transport_checks'] = sum(trial['transport_checks'] for history in histories for trial in history)
        result['transport_approvals'] = sum(any(trial['transport_approval'] for trial in history) for history in histories)
    return result


def verdict(design, cells):
    with patch.object(previous, 'ARMS_PATCH', ARMS_PATCH):
        return previous.verdict(design, cells)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
