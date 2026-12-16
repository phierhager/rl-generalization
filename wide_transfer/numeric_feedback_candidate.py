"""Construct and restore candidates from verified numerical feedback interventions."""

from functools import partial
from hashlib import sha256
from statistics import mean

import numpy as np

from wide_transfer import numeric_feedback_intervention_development as numeric
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform, transitions
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


TAG = 'checked_numeric_feedback'
CHALLENGES = 6
MAX_TARGETS = 17


class StoppedFit(Exception):
    """Stop candidate fitting on an authenticated loss or a mode mismatch."""


class PublicFeedback(numeric.Feedback):
    def start(self, observation):
        return super().start((observation,))

    def advance(self, state, command, observation):
        return super().advance(state, command, (observation,))


def encoded(model, commands, target):
    header = (TAG, model.radix, model.shift, model.threshold, model.commit, model.actions,
              tuple(map(float, model.fit)), model.rest, model.movement_scale, target)
    return ((header, commands),)


def restore(reference, rules, *, evidence=False):
    (header, commands), = rules
    tag, radix, shift, threshold, commit, actions, fit, rest, scale, target = header
    commands, actions = tuple(commands), tuple(actions)
    if (tag != TAG or radix < 2 or shift <= 0 or threshold <= 0 or scale <= 0
            or commit not in commands or actions != tuple(command for command in commands if command != commit)
            or len(fit) != 3 + 2*len(commands) or not actions or not np.isfinite((*fit, rest, scale, target)).all()):
        raise ValueError('a numerical policy needs the checked action catalogue and a finite fitted response')
    model = numeric.Dynamics(radix, shift, threshold, commit, actions, np.asarray(fit), rest, scale, ())
    actor = numeric.Feedback if evidence else PublicFeedback
    return DeadlineController(actor(model, commands, target, reference.fallback))


def challenges(sample, model, commands, fallback, seed):
    result = []
    for probe in (False, True):
        checks = []
        for index in range(CHALLENGES):
            actor = DeadlineController(numeric.Challenge(model, commands, fallback, f'{seed}:challenge:{index}', probe))
            path, _ = sample(actor)
            jumps = path[:, 2]//model.radix-path[:, 0]//model.radix
            markers = np.flatnonzero(jumps >= model.threshold)
            if len(markers):
                trial = path[markers[0]+1:markers[0]+8]
                checks.append(len(trial) == 7 and all(before == after for before, _, after in trial))
        result.append((len(checks), sum(checks)))
    return tuple(result)


def propose(world, reference, capability, deadline, seed, floor, score):
    """Fit, challenge, and search a feedback candidate before the entry audit."""
    start = world.spent
    mode = capability.catalogue.ordinary
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    resets, paths, scope = [], [], ()
    charges = dict(global_charge=0, scope_charge=0, fit_charge=0)
    stage = 'global_charge'

    def finish(status, options=()):
        return options, status, dict(start=start, **charges, numeric_resets=resets, numeric_scope=scope,
                                     numeric_status=status, numeric_digest=sha256(repr(paths).encode()).hexdigest())

    budget = numeric.DISCOVERY + 2*CHALLENGES + MAX_TARGETS*numeric.SEARCH_TRIALS
    if len(commands) < 3 or start+budget*(world.interface.horizon+1) > deadline:
        return finish('complete')
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))

    def sample(actor):
        before = world.spent
        try:
            trial, raw, charge, verified = authenticated_reset(world, reader, actor, mode, floor, score)
        finally:
            charges[stage] += world.spent-before
        resets.append((raw, charge, verified))
        if not verified:
            raise StoppedFit('mode_mismatch')
        if raw < floor:
            raise StoppedFit('ordinary_loss')
        return np.asarray(transitions(trial), dtype=np.int64).reshape(-1, 3), raw

    try:
        actor = DeadlineController(Uniform(commands, reference.fallback, f'{seed}:uniform'))
        for _ in range(numeric.DISCOVERY):
            path, _ = sample(actor)
            paths.append(tuple(map(tuple, path)))
        if any(len(path) < 17 for path in paths):
            return finish('complete')
        arrays = list(map(np.asarray, paths))
        description = numeric.encoding(arrays, commands, 'event')
        if description is None:
            return finish('complete')
        model = numeric.dynamics(arrays, commands, description)
        if model is None:
            return finish('complete')
        stage = 'scope_charge'
        scope = challenges(sample, model, commands, reference.fallback, seed)
        (control_trials, control_hits), (probe_trials, probe_hits) = scope
        if control_trials != CHALLENGES or probe_trials != CHALLENGES or control_hits > 1 or probe_hits < 5:
            return finish('complete')
        stage = 'fit_charge'
        make = partial(numeric.Feedback, model, commands, fallback=reference.fallback)
        scores = []
        for target in model.targets:
            candidate = DeadlineController(make(target))
            scores.append((mean(sample(candidate)[1] for _ in range(numeric.SEARCH_TRIALS)), target))
        value, target = max(scores)
        options = ((value-floor, TAG, encoded(model, commands, target)),) if value > floor else ()
        return finish('complete', options)
    except StoppedFit as cause:
        return finish(str(cause))
    except EnvelopeBreach:
        return finish('mode_mismatch')
