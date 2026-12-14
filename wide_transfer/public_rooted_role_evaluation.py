"""Evaluate protected passive composition and cue-triggered repair."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_rooted_composition as composition
from wide_transfer import public_rooted_role_transfer as method
from wide_transfer import public_targeted_role_evaluation as original


REFERENCE, COLD, WARM, PRIMARY = 'targeted_renewal', 'rooted_cold', 'rooted_archive', 'rooted_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
PREVIOUS_COLLECT, PREVIOUS_SUMMARY = original.collect, original.summarize
NAMESPACE = 'external-rooted-role-composition'
DRAWS, ENGINEERING, SHARDS = tuple(range(2089000, 2089512)), 2088999, 6
harness, live = original.harness, original.live


def collect(design, family, law, switch, seed, arm):
    if arm == REFERENCE:
        return PREVIOUS_COLLECT(design, family, law, switch, seed, original.PRIMARY)
    runtime = partial(method.run, cue_watch=arm == PRIMARY, require_cues=True)
    with patch.object(original.method, 'run', runtime):
        return PREVIOUS_COLLECT(design, family, law, switch, seed, original.ARMS[ARMS.index(arm)])


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = PREVIOUS_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        fit = attempt['fitted']
        trial.update(tree=fit.get('graph_tree'), tree_mode=fit.get('tree_mode'), root_queries=fit.get('root_queries', 0))
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    with (patch.multiple(original, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(original.original.method, 'restore', method.restore)):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(original, 'ARMS_PATCH', ARMS_PATCH):
        result = original.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        histories = [row['arms'][arm] for row in rows]
        trials = [trial for item in histories for trial in item['trials']]
        result.update(tree_fits=sum(trial['tree'] is True for trial in trials),
                      root_queries=sum(trial['root_queries'] for trial in trials),
                      root_approvals=sum(trial['approval'] and trial['tree_mode'] == 'root_only' for trial in trials),
                      tree_approvals=sum(trial['approval'] and trial['route'] == composition.TAG for trial in trials),
                      cue_alarms=sum(cause == 'checked_role_cue_changed' for item in histories for _, cause in item['alarms']))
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
