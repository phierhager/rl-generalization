"""Evaluate several checked program structures with shared protected accounting."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_graph_program_service as method
from wide_transfer import public_graph_transfer as graph
from wide_transfer import public_rooted_composition as rooted
from wide_transfer import public_rooted_role_evaluation as original


REFERENCE, COLD, WARM, PRIMARY = 'rooted_watch', 'program_cold', 'program_archive', 'program_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
PREVIOUS_COLLECT, PREVIOUS_SUMMARY = original.collect, original.summarize
NAMESPACE = 'external-checked-public-programs'
DRAWS, ENGINEERING, SHARDS = tuple(range(2095000, 2095512)), 2094999, 6
harness, live = original.harness, original.live


def root_fit(self, world, reference, capability, deadline, seed, floor, score):
    options, status, details = graph.Learner.fit(self, world, reference, capability, deadline, seed, floor, score)
    if options and options[0][2][0][0][0] == rooted.TAG:
        details.update(route=rooted.TAG, tree_mode=options[0][2][0][0][1])
    return options, status, details


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if arm == REFERENCE:
        with patch.object(original.method.Learner, 'fit', root_fit):
            return PREVIOUS_COLLECT(design, family, law, switch, seed, original.PRIMARY)
    runtime = partial(method.run_checked if fragment_transformations else method.run, motion_watch=arm == PRIMARY)
    with patch.object(original.method, 'run', runtime):
        return PREVIOUS_COLLECT(design, family, law, switch, seed, original.ARMS[ARMS.index(arm)])


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = PREVIOUS_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        fit = attempt['fitted']
        trial.update(cyclic=fit.get('cycle', False), cycle_archive=fit.get('cycle_archive'),
                     fragments=fit.get('fragments', False), fragment_archive=fit.get('fragment_archive', False),
                     preview=fit.get('preview_frame', False), preview_codecs=fit.get('preview_codecs', 0),
                     preview_probes=fit.get('preview_probes', 0))
    return outcome


def compare(design, identity, *, namespace=NAMESPACE, fragment_transformations=True):
    collector = partial(collect, fragment_transformations=fragment_transformations)
    with (patch.multiple(original, ARMS_PATCH=ARMS_PATCH, collect=collector, summarize=summarize),
          patch.object(original.method, 'restore', method.restore)):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(original, 'ARMS_PATCH', ARMS_PATCH):
        result = original.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        histories = [row['arms'][arm] for row in rows]
        trials = [trial for item in histories for trial in item['trials']]
        result.update(cycle_fits=sum(trial['cyclic'] for trial in trials),
                      cycle_reuses=sum(trial['approval'] and trial['cycle_archive'] is not None for trial in trials),
                      fragment_fits=sum(trial['fragments'] for trial in trials),
                      fragment_reuses=sum(trial['approval'] and trial['fragment_archive'] for trial in trials),
                      preview_fits=sum(trial['preview'] for trial in trials),
                      preview_codecs=sum(trial['preview_codecs'] for trial in trials),
                      preview_probes=sum(trial['preview_probes'] for trial in trials))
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
