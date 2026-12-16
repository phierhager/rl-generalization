"""Validate delayed action contrasts on protected, randomized observation windows."""

from dataclasses import astuple
from hashlib import sha256
from random import Random
from unittest.mock import patch

import numpy as np

from wide_transfer import clock_context_motion as coded
from wide_transfer import randomized_motion_witness as pulse
from wide_transfer.projected_delayed_control import ridge_fit


TAG = 'delayed_motion_witness'
LAGS = (1, 2, 3, 4)
BLOCK = max(LAGS) + 1
BASE_NOMINATE = coded.nominate
BASE_RESTORE = coded.restore
BASE_TAG = coded.TAG


class Window(coded.motion.Burst):
    """Draw a pulse and continuation independently before each fixed-length block acts."""

    def __init__(self, commands, seed, fallback):
        super().__init__(commands, seed, fallback)
        self.seed = seed
        self.records = []

    def start(self, observation):
        prefix = f'{self.seed}:window:{len(self.records)}'
        self.timing = Random(f'{prefix}:timing')
        self.treatments = Random(f'{prefix}:treatment')
        self.continuations = Random(f'{prefix}:continuation')
        self.records.append({})
        return super().start(observation)

    def action(self, age, _remaining, abort=False):
        if abort:
            return self.fallback
        position = age % BLOCK
        if not position:
            self.slot = self.timing.randrange(2)
            self.continuation = self.continuations.choice(self.commands)
            self.assigned = self.treatments.choice(self.commands)
        if position == self.slot:
            self.records[-1][age] = self.assigned, self.continuation
            return self.assigned
        return self.continuation


def windows(actions, records, roles, lag, commands):
    """Keep complete windows using only the prior clock and the assigned schedule."""
    arm = {command: index for index, command in enumerate(commands)}
    selected = []
    if len(actions) != len(records):
        raise ValueError('each protected reset requires its randomized block assignments')
    for reset, assigned in enumerate(records):
        for start, (treatment, continuation) in assigned.items():
            finish = start + lag
            if finish > actions.shape[1] or (start + roles.offset) % roles.period + lag >= roles.period:
                continue
            if actions[reset, start] != treatment or np.any(actions[reset, start + 1:finish] != continuation):
                raise ValueError('a randomized block differed from its preassigned commands')
            selected.append((reset, start, arm[treatment], arm[continuation]))
    return np.asarray(selected, dtype=int).reshape(-1, 4).T


def features(states, treatments, continuation, lag):
    nuisance = states if lag == 1 else coded.action_features(states, continuation)
    # Only the treatment columns differ between a candidate contrast and its comparison.
    return nuisance, np.concatenate((nuisance, coded.action_features(states, treatments)[..., 6:]), axis=-1)


def fit_lag(words, actions, commands, records, roles, basis, lag):
    resets, ages, assigned, after = windows(actions, records, roles, lag, commands)
    if not len(ages):
        return None
    readings, context = np.divmod(words // roles.period, roles.contexts)
    x, z = np.divmod(readings, basis['factor'])
    x, z = ((value - center) / scale for value, center, scale in
            zip((x, z), basis['means'], basis['scales'], strict=True))
    start = coded.state_features(x[resets, ages], z[resets, ages])
    tail = np.eye(len(commands))[after]
    simpler, full = features(start, np.eye(len(commands))[assigned], tail, lag)
    observed = x[resets, ages + lag]
    # Prospective reset order is established before seeing the response.
    train, select, check = (resets % 3 == index for index in range(3))
    if not all(np.any(fold) for fold in (train, select, check)):
        return None
    controlled = ridge_fit(full[train], observed[train], coded.RIDGE)
    blind = ridge_fit(simpler[train], observed[train], coded.RIDGE)
    selection = float(np.mean(np.square(simpler[select] @ blind - observed[select])
                              - np.square(full[select] @ controlled - observed[select])))
    return dict(lag=lag, selection=selection, weights=controlled, blind=blind, check=check,
                start=start, observed=observed, full=full, simpler=simpler, tail=tail,
                assigned=assigned, context=context[resets, ages])


def evaluate_lag(fit, commands, contexts, seed):
    check, lag = fit['check'], fit['lag']
    count = int(check.sum())
    state = np.broadcast_to(fit['start'][check, None, :], (count, len(commands), 6))
    treatments = np.broadcast_to(np.eye(len(commands)), (count, len(commands), len(commands)))
    tail = fit['tail'][check, None, :]
    _, design = features(state, treatments, np.broadcast_to(tail, (count, len(commands), tail.shape[-1])), lag)
    predicted = design @ fit['weights']
    center = predicted.mean(axis=1)
    contrast = predicted - center[:, None]
    observed = fit['observed'][check] - center
    strata, assignments = fit['context'][check], fit['assigned'][check]
    estimates = pulse.context_witness(strata, observed, contrast, assignments)
    rng = Random(f'{seed}:lagged-placebo')
    labels = np.asarray([rng.randrange(len(commands)) for _ in range(count)], dtype=int)
    placebo = pulse.context_witness(strata, observed, contrast, labels)
    return dict(pulses=count, contexts=estimates, placebo_contexts=placebo,
                supported=pulse.witnessed(estimates, contexts), placebo=pulse.witnessed(placebo, contexts))


def checked_model(words, actions, commands, records, seed, lags):
    order = pulse.prospective_order(len(words))
    words, actions, records = words[order], actions[order], [records[index] for index in order]
    roles, basis, proof = pulse.motion_fit(words, actions, commands)
    if basis is None:
        return None, proof
    candidates = [candidate for lag in lags
                  if (candidate := fit_lag(words, actions, commands, records, roles, basis, lag))]
    if not candidates:
        return None, dict(proof, status='unresolved_windows')
    chosen = max(candidates, key=lambda item: (item['selection'], -item['lag']))
    check, lag = chosen['check'], chosen['lag']
    actual = chosen['observed'][check]
    final = float(np.mean(np.square(chosen['full'][check] @ chosen['weights'] - actual)))
    blind_final = float(np.mean(np.square(chosen['simpler'][check] @ chosen['blind'] - actual)))
    witness = evaluate_lag(chosen, commands, roles.contexts, seed)
    proof.update(lag=lag, selection_lifts=tuple((item['lag'], item['selection']) for item in candidates),
                 window_final=final, window_blind_final=blind_final, witness=witness)
    if final > coded.MAX_MOTION_ERROR or not witness['supported'] or witness['placebo']:
        return None, dict(proof, status='unverified_action_effect')
    spec = (astuple(roles), basis['factor'], tuple(commands), basis['means'], basis['scales'],
            tuple(float(value) for value in chosen['weights']), basis['limits'], lag)
    return spec, dict(proof, status='validated')


class Policy(coded.Policy):
    """Apply the first action of the checked contrast, then replan from the next reading."""

    def __init__(self, reference, spec, setpoint, recorded):
        super().__init__(reference, spec[:-1], setpoint, recorded)
        self.lag = spec[-1]

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, word, base = context
        phase = (age + self.role.offset) % self.role.period
        if (type(word) is not int or word % self.role.period != phase or phase + self.lag >= self.role.period
                or remaining <= self.lag):
            return self.reference.action(base, remaining)
        continuation = self.reference.action(base, remaining)
        key = word, continuation
        if key not in self.cache:
            quotient, target = divmod(word // self.role.period, self.role.contexts)
            principal, subsidiary = divmod(quotient, self.factor)
            x = (principal - self.means[0]) / self.scales[0]
            z = (subsidiary - self.means[1]) / self.scales[1]
            if abs(x) > 12. or abs(z) > 12.:
                return continuation
            state = np.broadcast_to(coded.state_features(x, z), (len(self.commands), 6))
            suffix = self.eye[self.commands.index(continuation)] if continuation in self.commands else self.eye.mean(axis=0)
            _, design = features(state, self.eye, np.broadcast_to(suffix, self.eye.shape), self.lag)
            self.cache[key] = self.commands[int(np.argmin(np.abs(design @ self.weights - self.setpoints[target])))]
        return self.cache[key]


def restore(reference, horizon, rules, *, evidence=False):
    tag, spec, setpoint = rules[0][0]
    if tag == BASE_TAG:
        return BASE_RESTORE(reference, horizon, rules, evidence=evidence)
    if tag != TAG:
        raise ValueError('expected a checked action-response program')
    return coded.DeadlineController(Policy(reference, spec, setpoint, evidence))


def nominate(world, reference, capability, cutoff, seed, lags):
    actors = []

    def actor(*args):
        selected = Window(*args)
        actors.append(selected)
        return selected

    def check(words, actions, commands):
        records = actors[0].records
        spec, proof = checked_model(words, actions, commands, records, seed, lags)
        survey = sha256(repr((words.tolist(), actions.tolist(), records)).encode()).hexdigest()
        return spec, dict(proof, survey_sha256=survey)

    with (patch.object(coded.motion, 'Burst', actor),
          patch.multiple(coded, model=check, TAG=TAG, restore=restore)):
        choices, proof = BASE_NOMINATE(world, reference, capability, cutoff, seed)
    return choices[coded.CONDITIONED], proof
