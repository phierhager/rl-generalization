"""Compare context-guided motion and the prior monitored live portfolio."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_completion_evaluation as previous
from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_service as learner


REFERENCE, COLD, WARM, PRIMARY = 'completion_watch', 'clock_motion_cold', 'clock_motion_archive', 'clock_motion_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
BASE_SUMMARY = previous.summarize
NAMESPACE = 'external-clock-context-motion'
DRAWS, ENGINEERING, SHARDS = tuple(range(2200000, 2200512)), 2199999, 6
harness, live = previous.harness, previous.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('all comparison arms use validated fragment transformations')
    monitored, archived = arm in (REFERENCE, PRIMARY), arm != COLD
    common = dict(fast_archive=archived, rapid_archive=archived, reuse_composition=archived,
                  selective=archived, motion_watch=monitored, probe_pairs=monitored,
                  reuse_anonymous=archived, challenge_repair=True, isolate_reply_lags=monitored)
    settings = (partial(previous.learner.run, **common) if arm == REFERENCE else
                partial(learner.run, clock_archive=archived, **common))
    shared = previous.prior.prior.shared.original
    original = shared.original
    channel = original.PRIMARY if arm == REFERENCE else original.ARMS[ARMS.index(arm)]
    with patch.object(original.method, 'run', settings):
        return shared.PREVIOUS_COLLECT(design, family, law, switch, seed, channel)


def summarize(design, family, law, seed, outcomes, switch, clocks, width):
    result = BASE_SUMMARY(design, family, law, seed, outcomes, switch, clocks, width)
    for trial, attempt in zip(result['trials'], outcomes['attempts'], strict=True):
        mode = attempt['fitted'].get('clock_archive')
        trial['clock_motion_status'] = mode
        trial['clock_motion_approval'] = trial['approval'] and trial['route'] == coded.TAG
        trial['clock_motion_reuse'] = trial['clock_motion_approval'] and mode == 'rechecked'
        if trial['clock_motion_reuse']:
            trial['reused'] = True
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    with (patch.multiple(previous, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(previous.learner, 'restore', learner.restore)):
        return previous.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(previous, 'ARMS_PATCH', ARMS_PATCH):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    groups = [row['arms'][arm]['trials'] for row in rows]
    result.update(clock_motion_initial=sum(group[0]['clock_motion_approval'] for group in groups),
                  clock_motion_repairs=sum(any(trial['clock_motion_approval'] and trial['start'] >= row['switch']
                                               for trial in group[1:])
                                           for row, group in zip(rows, groups, strict=True)),
                  clock_motion_recertifications=sum(trial['clock_motion_reuse'] for group in groups for trial in group),
                  clock_motion_alarms=sum(cause == 'clock_context_motion_changed'
                                          for row in rows for _, cause in row['arms'][arm]['alarms']))
    # The inherited total already counts approved retained policies through the reused trial flag.
    result['graph_recertifications'] -= result['completion_recertifications']
    return result


def verdict(design, cells):
    with patch.multiple(previous, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH):
        report = previous.verdict(design, cells)
    eligible = [row for row in cells if row['arm'] == PRIMARY and row['law'] in
                ('stationary', 'dynamics', 'objective', 'observation', 'actions')]
    report['families_with_clock_motion'] = sorted({row['family'] for row in eligible
                                                   if row['clock_motion_initial'] or row['clock_motion_repairs']})
    return report


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
