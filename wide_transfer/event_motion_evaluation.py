"""Evaluate learned motion history and observed event timing under common qualification gates."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import decision_program_evaluation as previous
from wide_transfer import decision_program_portfolio as reference
from wide_transfer import event_motion_service as method


REFERENCE, COLD, WARM, PRIMARY = 'shared_watch', 'event_cold', 'event_archive', 'event_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-event-motion-history'
DRAWS, ENGINEERING, SHARDS = tuple(range(2098000, 2098512)), 2097999, 6
harness, live = previous.harness, previous.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('retain the same checked fragment transformations in every arm')
    if arm == REFERENCE:
        runner = partial(reference.run, motion_watch=True, probe_pairs=True)
        setting = previous.original.original.PRIMARY
    else:
        runner = partial(method.run, motion_watch=arm == PRIMARY, probe_pairs=arm == PRIMARY, goal_geometry=True)
        setting = previous.original.original.ARMS[ARMS.index(arm)]
    with patch.object(previous.original.original.method, 'run', runner):
        return previous.original.PREVIOUS_COLLECT(design, family, law, switch, seed, setting)


def compare(design, identity, *, namespace=NAMESPACE):
    module = previous.original
    with (patch.multiple(module, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=previous.summarize),
          patch.object(module.method, 'restore', method.restore)):
        return module.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(previous, 'ARMS_PATCH', ARMS_PATCH):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    histories = [row['arms'][arm] for row in rows]
    for name, tag in (('events', method.events.TAG), ('history', method.history.TAG), ('settled', method.geometry.TAG)):
        result[f'{name}_initial'] = sum(case['initial'] is not None and case['trials'][0]['route'] == tag
                                         for case in histories)
        result[f'{name}_repairs'] = sum(any(trial['start'] >= row['switch'] and trial['approval'] and trial['route'] == tag
                                            for trial in case['trials'][1:])
                                       for row, case in zip(rows, histories, strict=True))
    result['event_alarms'] = sum(any(cause == 'checked_renewal_events_changed' for _, cause in case['alarms'])
                                 for case in histories)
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
