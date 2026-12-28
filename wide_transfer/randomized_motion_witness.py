"""Check predicted motion responses against independently randomized commands."""

from dataclasses import astuple
from math import log
from random import Random
from unittest.mock import patch

import numpy as np

from wide_transfer import clock_context_motion as coded


BURST, PULSE_ERROR, WITNESS = 'burst_absolute_error', 'pulse_absolute_error', 'pulse_witness'
ARMS = BURST, PULSE_ERROR, WITNESS
BLOCK = 4
MIN_PER_COMMAND, WITNESS_ALPHA = 4, .01
CALIBRATION = .5, 1.5


class PulseBurst(coded.motion.Burst):
    """Insert one independently randomized command per four-step burst block."""

    def __init__(self, commands, seed, fallback):
        super().__init__(commands, seed, fallback)
        self.seed = seed
        self.pulses = []

    def start(self, observation):
        self.pulse_rng = Random(f'{self.seed}:commands:{len(self.pulses)}')
        self.timing_rng = Random(f'{self.seed}:timing:{len(self.pulses)}')
        self.pulses.append({})
        return super().start(observation)

    def action(self, age, remaining, abort=False):
        if abort:
            return self.fallback
        position = age % BLOCK
        if position == 0:
            self.slot = self.timing_rng.randrange(BLOCK)
        burst = super().action(age, remaining)
        if position != self.slot:
            return burst
        command = self.pulse_rng.choice(self.commands)
        self.pulses[-1][age] = command
        return command


def prospective_order(count):
    """Place sequential training, selection and untouched resets in the coded folds."""
    fold = np.arange(count) % 3
    return np.argsort(np.argsort(fold, kind='stable'))


def motion_fit(words, actions, commands):
    development = words[np.arange(len(words)) % 3 != 2]
    roles = coded.roles(development)
    if roles is None:
        return None, None, dict(status='unresolved_roles')
    periods = np.arange(words.shape[1]) + roles.offset
    holdout = words[coded.CHECK]
    inside = periods[:-1] % roles.period != roles.period - 1
    contexts = (holdout // roles.period) % roles.contexts
    if not np.all(holdout % roles.period == periods % roles.period) or not coded.valid_context(contexts, inside):
        return None, None, dict(status='failed_role_holdout', roles=astuple(roles))

    quotient = words // roles.period // roles.contexts
    indicators = (actions[..., None] == np.asarray(commands)).astype(float)
    candidates = [fit for factor in range(1, coded.FACTOR_MAX + 1)
                  if (fit := coded.fit_factor(quotient, indicators, factor)) is not None]
    if not candidates:
        return None, None, dict(status='unresolved_control', roles=astuple(roles))
    selected = min(candidates, key=lambda item: (item['selection'], item['factor']))
    proof = {key: selected[key] for key in ('factor', 'final', 'blind_final', 'limits')}
    proof['roles'] = astuple(roles)
    return roles, selected, proof


def pulse_ids(actions, commands, records):
    indices = {command: index for index, command in enumerate(commands)}
    assignments = np.full(actions.shape, -1, dtype=int)
    if len(actions) != len(records):
        raise ValueError('each protected reset must record its own randomized commands')
    for row, pulses in enumerate(records):
        for age, command in pulses.items():
            if age >= actions.shape[1]:
                continue
            if actions[row, age] != command:
                raise ValueError('an instrument was overridden in the authenticated survey')
            assignments[row, age] = indices[command]
    return assignments


def context_witness(contexts, observed, contrasts, actions):
    assigned = contrasts[np.arange(len(actions)), actions]
    biggest = np.abs(contrasts).max(axis=1).clip(.01)
    factors = 1. + .5 * (assigned / biggest) * np.clip(observed / biggest, -1., 1.)
    results = []
    for context in range(contexts.max() + 1 if contexts.size else 0):
        relevant = contexts == context
        energy = float(np.square(assigned[relevant]).sum())
        response = float(assigned[relevant] @ observed[relevant])
        results.append(dict(counts=np.bincount(actions[relevant], minlength=contrasts.shape[1]).tolist(),
                            calibration=response / energy if energy > 1.e-12 else None,
                            log_evidence=float(np.log(factors[relevant]).sum())))
    return results


def witnessed(values, count):
    return len(values) == count and all(min(item['counts']) >= MIN_PER_COMMAND
                                      and item['calibration'] is not None
                                      and CALIBRATION[0] <= item['calibration'] <= CALIBRATION[1]
                                      and item['log_evidence'] >= log(count / WITNESS_ALPHA)
                                      for item in values)


def inspect_pulses(words, actions, commands, records, roles, fit, seed):
    assigned = pulse_ids(actions, commands, records)[coded.CHECK]
    epis, age = np.nonzero(assigned >= 0)
    quotient = words[coded.CHECK] // roles.period
    readings, contexts = np.divmod(quotient, roles.contexts)
    primary, secondary = np.divmod(readings, fit['factor'])
    scaled_primary = (primary - fit['means'][0]) / fit['scales'][0]
    scaled_secondary = (secondary - fit['means'][1]) / fit['scales'][1]
    states = coded.state_features(scaled_primary[epis, age], scaled_secondary[epis, age])
    design = coded.action_features(np.broadcast_to(states[:, None, :], (len(age), len(commands), states.shape[-1])),
                                   np.broadcast_to(np.eye(len(commands)), (len(age), len(commands), len(commands))))
    predicted = design @ fit['controlled']
    average = predicted.mean(axis=-1)
    contrasts = predicted - average[:, None]
    observed = scaled_primary[epis, age + 1] - average
    strata = contexts[epis, age]
    estimates = context_witness(strata, observed, contrasts, assigned[epis, age])
    rng = Random(f'{seed}:independent-placebo')
    labels = np.fromiter((rng.randrange(len(commands)) for _ in age), dtype=int, count=len(age))
    placebo = context_witness(strata, observed, contrasts, labels)
    return dict(pulses=len(age), contexts=estimates, placebo_contexts=placebo,
                supported=witnessed(estimates, roles.contexts), placebo=witnessed(placebo, roles.contexts))


def checked_model(words, actions, commands, records, seed, arm):
    order = prospective_order(len(words))
    ordered_words, ordered_actions = words[order], actions[order]
    roles, fit, proof = motion_fit(ordered_words, ordered_actions, commands)
    if fit is None:
        return None, proof
    if arm == WITNESS:
        proof['witness'] = inspect_pulses(ordered_words, ordered_actions, commands, [records[i] for i in order],
                                          roles, fit, seed)
        supported = proof['witness']['supported']
    else:
        supported = fit['blind_final'] - fit['final'] >= coded.MIN_COMMAND_LIFT
    if fit['final'] > coded.MAX_MOTION_ERROR or not supported:
        return None, dict(proof, status='unverified_action_effect')
    spec = (astuple(roles), fit['factor'], tuple(commands), fit['means'], fit['scales'],
            tuple(float(value) for value in fit['controlled']), fit['limits'])
    return spec, dict(proof, status='validated')


def nominate(world, reference, capability, cutoff, seed, arm):
    original_actor = coded.motion.Burst
    actors = []

    def actor(*args):
        trial = (original_actor if arm == BURST else PulseBurst)(*args)
        actors.append(trial)
        return trial

    def check(words, actions, commands):
        records = actors[0].pulses if arm == WITNESS else ()
        return checked_model(words, actions, commands, records, seed, arm)

    with patch.object(coded.motion, 'Burst', actor), patch.object(coded, 'model', check):
        choices, proof = coded.nominate(world, reference, capability, cutoff, seed)
    return choices[coded.CONDITIONED], proof
