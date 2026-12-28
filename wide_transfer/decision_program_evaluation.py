"""Compare shared evidence and structural challenges under established qualification gates."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import decision_program_portfolio as method
from wide_transfer import public_graph_program_service as predecessor
from wide_transfer import public_program_evaluation as original


REFERENCE, COLD, WARM, PRIMARY = 'checked_watch', 'shared_cold', 'shared_archive', 'shared_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
ORIGINAL_SUMMARY = original.summarize
NAMESPACE = 'external-shared-decision-programs'
DRAWS, ENGINEERING, SHARDS = tuple(range(2096000, 2096512)), 2095999, 6
harness, live = original.harness, original.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('both learners must use the checked fragment transformations')
    if arm == REFERENCE:
        runtime = partial(predecessor.run_checked, motion_watch=True)
        setting = original.original.PRIMARY
    else:
        runtime = partial(method.run, motion_watch=arm == PRIMARY, probe_pairs=arm == PRIMARY)
        setting = original.original.ARMS[ARMS.index(arm)]
    with patch.object(original.original.method, 'run', runtime):
        return original.PREVIOUS_COLLECT(design, family, law, switch, seed, setting)


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = ORIGINAL_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        trial['structured_candidate'] = attempt['fitted'].get('structured_candidate')
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    with (patch.multiple(original, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(original.method, 'restore', method.restore)):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(original, 'ARMS_PATCH', ARMS_PATCH):
        result = original.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        histories = [row['arms'][arm] for row in rows]
        for name, tag in (('takeaway', method.takeaway.TAG), ('context', method.context.TAG), ('feedback', method.feedback.TAG)):
            result[f'{name}_initial'] = sum(case['initial'] is not None and case['trials'][0]['route'] == tag for case in histories)
            result[f'{name}_repairs'] = sum(any(trial['start'] >= row['switch'] and trial['approval'] and trial['route'] == tag
                                               for trial in case['trials'][1:])
                                          for row, case in zip(rows, histories, strict=True))
        result['circuit_withdrawals'] = sum(any(cause == 'command_pair_pressure_loss' for _, cause in case['alarms']) for case in histories)
        result['compiled_clock_alarms'] = sum(any(cause == 'checked_compiled_clock_changed' for _, cause in case['alarms'])
                                              for case in histories)
    return result


def verdict(design, cells):
    with patch.object(original, 'ARMS_PATCH', ARMS_PATCH):
        return original.verdict(design, cells)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
