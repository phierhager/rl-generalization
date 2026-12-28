"""Evaluate checked reply and motion learning under the retained qualification gates."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import decision_program_evaluation as shared
from wide_transfer import event_motion_evaluation as prior
from wide_transfer import event_motion_service as reference
from wide_transfer import observed_dynamics_service as learner


REFERENCE, COLD, WARM, PRIMARY = 'event_watch', 'observed_cold', 'observed_archive', 'observed_watch'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'external-observed-dynamics'
DRAWS, ENGINEERING, SHARDS = tuple(range(2100000, 2100512)), 2099999, 6
harness, live = prior.harness, prior.live


def collect(design, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('both learners use the same checked fragment transformations')
    if arm == REFERENCE:
        runner = partial(reference.run, motion_watch=True, probe_pairs=True, goal_geometry=True)
        setting = shared.original.original.PRIMARY
    else:
        runner = partial(learner.run, motion_watch=arm == PRIMARY, probe_pairs=arm == PRIMARY,
                         reuse_anonymous=arm != COLD, challenge_repair=arm == PRIMARY,
                         isolate_reply_lags=arm == PRIMARY)
        setting = shared.original.original.ARMS[ARMS.index(arm)]
    with patch.object(shared.original.original.method, 'run', runner):
        return shared.original.PREVIOUS_COLLECT(design, family, law, switch, seed, setting)


def summarize(design, family, law, seed, history, switch, clocks, width):
    outcome = shared.summarize(design, family, law, seed, history, switch, clocks, width)
    floor = design.FAMILIES[family].baseline
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        challenges = [entry for entry in attempt['fitted']['source'] if entry[0] == 'precertification_command_pair']
        trial['repair_challenges'] = len(challenges)
        trial['failed_repair_challenge'] = any(raw < floor and valid for _, raw, _, valid in challenges)
    return outcome


def compare(design, identity, *, namespace=NAMESPACE):
    module = shared.original
    with (patch.multiple(module, **ARMS_PATCH, ARMS_PATCH=ARMS_PATCH, collect=collect, summarize=summarize),
          patch.object(module.method, 'restore', learner.restore)):
        return module.compare(design, identity, namespace=namespace)


def cell(design, rows, arm):
    with patch.object(prior, 'ARMS_PATCH', ARMS_PATCH):
        output = prior.cell(design, rows, arm)
    if output['family'] == design.REFUSAL:
        return output
    histories = [row['arms'][arm] for row in rows]
    for name, tag in (('named_reply', learner.named.overlap.TAG), ('anonymous_reply', learner.anonymous.TAG)):
        output[f'{name}_proposals'] = sum(any(trial['structured_candidate'] == tag for trial in case['trials'])
                                          for case in histories)
        output[f'{name}_initial'] = sum(case['initial'] is not None and case['trials'][0]['route'] == tag
                                        for case in histories)
        output[f'{name}_repairs'] = sum(any(trial['start'] >= row['switch'] and trial['approval'] and trial['route'] == tag
                                           for trial in case['trials'][1:])
                                      for row, case in zip(rows, histories, strict=True))
    output['isolated_timing_alarms'] = sum(any(cause == 'isolated_reply_timing_changed' for _, cause in case['alarms'])
                                           for case in histories)
    output['repair_challenges'] = sum(trial['repair_challenges'] for case in histories for trial in case['trials'])
    output['repair_challenge_declines'] = sum(any(trial['failed_repair_challenge'] for trial in case['trials'])
                                             for case in histories)
    output['postchange_readmissions'] = sum(any(trial['approval'] and row['switch'] <= trial['start']
                                                 and trial['finish'] <= row['clocks']['final'] for trial in case['trials'])
                                            for row, case in zip(rows, histories, strict=True))
    return output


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
