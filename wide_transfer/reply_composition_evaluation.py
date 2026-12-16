"""Evaluate checked reply composition under the inherited protected-policy gates."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_reply_composition_service as learner
from wide_transfer import decision_program_evaluation as shared
from wide_transfer import structure_transport_evaluation as prior
from wide_transfer import transported_reply_service as reference


REFERENCE, COLD, WARM, PRIMARY = 'transfer_watch', 'composition_cold', 'composition_archive', 'composition_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-checked-reply-composition'
DRAWS, ENGINEERING, SHARDS = tuple(range(2102000, 2102512)), 2101999, 6
harness, live = prior.harness, prior.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('all arms use the same checked fragment transformations')
    monitored = arm in (REFERENCE, PRIMARY)
    runner = reference.run if arm == REFERENCE else partial(learner.run, reuse_composition=arm != COLD,
                                                            rapid_archive=arm != COLD, selective=arm != COLD)
    settings = partial(runner, motion_watch=monitored, probe_pairs=monitored, reuse_anonymous=arm != COLD,
                       challenge_repair=monitored, isolate_reply_lags=monitored)
    original = shared.original.original
    channel = original.PRIMARY if arm == REFERENCE else original.ARMS[ARMS.index(arm)]
    with patch.object(original.method, 'run', settings):
        return shared.original.PREVIOUS_COLLECT(design, family, law, switch, seed, channel)


def serial(rules):
    if not rules:
        return False
    tag, _, payload = rules[0][0]
    if tag == learner.SERIAL_LABELED:
        return True
    return bool(tag == learner.learned.anonymous.TAG and payload[0][2])


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcomes = prior.summarize(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(outcomes['trials'], history['attempts'], strict=True):
        phases = [entry[0] for entry in attempt['fitted']['source']]
        trial.update(paired_probe_episodes=phases.count('protected_adjacent_requests'),
                     short_frame_episodes=phases.count('rapid_reply_scaffold'),
                     serialized_approval=bool(attempt['approved'] and serial(attempt['rules'])))
    return outcomes


def compare(design, identity, *, namespace=NAMESPACE):
    module = shared.original
    with (patch.multiple(module, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(module.method, 'restore', learner.restore)):
        return module.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        result = prior.cell(design, rows, arm)
    if result['family'] != design.REFUSAL:
        policies = [row['arms'][arm]['trials'] for row in rows]
        result['paired_probe_episodes'] = sum(trial['paired_probe_episodes'] for group in policies for trial in group)
        result['short_frame_episodes'] = sum(trial['short_frame_episodes'] for group in policies for trial in group)
        result['serialized_initial'] = sum(group[0]['serialized_approval'] for group in policies)
        result['serialized_repairs'] = sum(any(trial['serialized_approval'] and trial['start'] >= row['switch']
                                               for trial in group[1:]) for row, group in zip(rows, policies, strict=True))
        result['rapid_rebindings'] = sum(any(trial['short_frame_episodes'] and trial['reused']
                                             and trial['fit_resets'] < 30 for trial in group[1:]) for group in policies)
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
