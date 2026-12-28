"""Compare frozen acquisition with partial roles and directed protected probes."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_graph_transfer_evaluation as original
from wide_transfer import public_targeted_role_transfer as method


REFERENCE, COLD, WARM, PRIMARY = 'renewed_graph', 'targeted_cold', 'targeted_archive', 'targeted_renewal'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
PREVIOUS_COLLECT, PREVIOUS_SUMMARY = original.collect, original.summarize
NAMESPACE = 'external-targeted-role-evidence'
DRAWS, ENGINEERING, SHARDS = tuple(range(2087000, 2087512)), 2086999, 6
harness, live = original.harness, original.live


def collect(design, family, law, switch, seed, arm):
    if arm == REFERENCE:
        return PREVIOUS_COLLECT(design, family, law, switch, seed, original.PRIMARY)
    previous_arm = original.ARMS[ARMS.index(arm)]
    with patch.object(original.method, 'run', method.run):
        return PREVIOUS_COLLECT(design, family, law, switch, seed, previous_arm)


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = PREVIOUS_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        info = attempt['fitted']
        trial.update(role_frame=info.get('graph_frame'), role_path=info.get('graph_path'), targeted=info.get('graph_targeted'))
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    with patch.multiple(original, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(original, 'ARMS_PATCH', ARMS_PATCH):
        result = original.cell(design, rows, arm)
    if result['family'] != design.REFUSAL and arm != REFERENCE:
        trials = [trial for row in rows for trial in row['arms'][arm]['trials']]
        result.update(role_frames=sum(trial['role_frame'] is True for trial in trials),
                      role_paths=sum(trial['role_path'] is True for trial in trials),
                      targeted_batches=sum(trial['targeted'] is True for trial in trials))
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
