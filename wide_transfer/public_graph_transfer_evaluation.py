"""Evaluate public graph discovery, composition and live recertification."""

from functools import partial
from hashlib import sha256
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_graph_transfer as method
from wide_transfer import public_segment_count_evaluation as original


REFERENCE, COLD, WARM, PRIMARY = 'counted_service', 'cold_graph', 'archived_graph', 'renewed_graph'
ARMS = REFERENCE, COLD, WARM, PRIMARY
NAMESPACE = 'external-public-role-graphs'
DRAWS, ENGINEERING, SHARDS = tuple(range(2077000, 2077512)), 2076999, 6
live, harness = original.live, original.harness
PREVIOUS_SUMMARY = original.summarize
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)


def collect(design, family, law, switch, seed, arm):
    world = design.Episodes(family, law, switch, f'{seed}:world')
    try:
        spec = design.FAMILIES[family]
        if spec.qualified and (world.baseline != spec.baseline or world.interface.horizon != spec.horizon):
            raise ValueError('validate the actual horizon and retreat before learning')
        stream = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        reference, floor, score = design.reference(world), world.baseline, lambda _: world.raw
        with live.fault_clock(world):
            if arm == REFERENCE:
                return original.method.run(world, reference, stream, floor, score, archive=True, renew=True)
            return method.run(world, reference, stream, floor, score, archive=arm in (WARM, PRIMARY), renew=arm == PRIMARY)
    finally:
        world.close()


def summarize(design, family, law, seed, history, switch, clocks, width):
    with patch.object(original.method, 'restore', method.restore):
        outcome = PREVIOUS_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        fit = attempt['fitted']
        archive = fit.get('graph_archive')
        trial.update(count_reused=trial['reused'], reused=attempt['approved'] and archive == 'rebound',
                     graph_archive=archive, graph_tested=fit.get('graph_tested', 0), graph=fit.get('graph', False),
                     supported_signs=fit.get('supported', 0), graph_positive=fit.get('graph_positive', 0))
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    with patch.multiple(original, **ARMS_PATCH, collect=collect, summarize=summarize):
        return original.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.multiple(original, **ARMS_PATCH):
        result = original.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    histories = [row['arms'][arm] for row in rows]
    trials = [trial for item in histories for trial in item['trials']]
    graph_recertifications = result['count_recertifications']
    result.update(graph_initial=sum(item['initial'] is not None and item['trials'][0]['route'] == method.composition.TAG
                                    for item in histories),
                  graph_recertifications=graph_recertifications,
                  count_recertifications=sum(trial['count_reused'] for trial in trials),
                  graph_fits=sum(trial['graph'] for trial in trials),
                  graph_queries=sum(trial['graph_tested'] for trial in trials),
                  graph_positive_queries=sum(trial['graph_positive'] for trial in trials))
    return result


def verdict(design, cells):
    graph_recoveries = [dict(row, count_recertifications=row['graph_recertifications'])
                        if 'graph_recertifications' in row else row for row in cells]
    with patch.multiple(original, **ARMS_PATCH):
        return original.verdict(design, graph_recoveries)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
