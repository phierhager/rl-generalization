"""Evaluate escalating motion evidence alongside checked reply composition."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_motion_reply_service as learner
from wide_transfer import checked_reply_composition_service as reference
from wide_transfer import reply_composition_evaluation as prior


REFERENCE, COLD, WARM, PRIMARY = 'composition_watch', 'escalation_cold', 'escalation_archive', 'escalation_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-escalated-motion-evidence'
DRAWS, ENGINEERING, SHARDS = tuple(range(2103000, 2103512)), 2102999, 6
harness, live = prior.harness, prior.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('all arms use the same checked fragment transformations')
    monitored = arm in (REFERENCE, PRIMARY)
    archive = arm != COLD
    runner = reference.run if arm == REFERENCE else partial(learner.run, fast_archive=archive)
    settings = partial(runner, reuse_composition=archive, rapid_archive=archive, selective=archive,
                       motion_watch=monitored, probe_pairs=monitored, reuse_anonymous=archive,
                       challenge_repair=monitored, isolate_reply_lags=monitored)
    original = prior.shared.original.original
    channel = original.PRIMARY if arm == REFERENCE else original.ARMS[ARMS.index(arm)]
    with patch.object(original.method, 'run', settings):
        return prior.shared.original.PREVIOUS_COLLECT(design, family, law, switch, seed, channel)


def summarize(design, family, law, seed, history, switch, clocks, width):
    result = prior.summarize(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
        stages = {record[0] for record in attempt['fitted']['source']}
        short = 'motion_short_held_check' in stages
        full = 'motion_held_source' in stages
        trial.update(short_motion_check=short, extended_motion=full,
                     short_motion_approval=bool(short and not full and trial['approval'] and trial['reused']))
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    module = prior.shared.original
    with (patch.multiple(module, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(module.method, 'restore', learner.restore)):
        return module.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        result = prior.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        trials = [trial for row in rows for trial in row['arms'][arm]['trials']]
        result['short_motion_checks'] = sum(trial['short_motion_check'] for trial in trials)
        result['extended_motion_surveys'] = sum(trial['extended_motion'] for trial in trials)
        result['short_motion_approvals'] = sum(trial['short_motion_approval'] for trial in trials)
    return result


def verdict(design, cells):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        return prior.verdict(design, cells)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
