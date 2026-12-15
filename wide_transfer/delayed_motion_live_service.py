"""Recheck a learned delayed motion response before reusing its controller."""

from unittest.mock import patch

import numpy as np

from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_service as service
from wide_transfer import delayed_motion_witness as delayed


BASE_FORECAST, BASE_RUN = service.forecast_matches, service.run


def eligible_windows(actor, actions):
    """Use passive forecasts only where the logged continuation matches the fitted one."""
    lag = actor.lag
    options = np.asarray(actor.commands)
    valid = np.isin(actions, options)
    good = valid[:, :actions.shape[1] - lag + 1].copy()
    if lag > 1:
        next_command = actions[:, 1:1 + good.shape[1]]
        good &= np.isin(next_command, options)
        for offset in range(2, lag):
            good &= actions[:, offset:offset + good.shape[1]] == next_command
    age = np.arange(good.shape[1])
    good &= ((age + actor.role.offset) % actor.role.period + lag < actor.role.period)
    reset, start = np.nonzero(good)
    commands = {command: index for index, command in enumerate(actor.commands)}
    applied = np.asarray([commands[action] for action in actions[reset, start]], dtype=int)
    tail = (np.asarray([commands[action] for action in actions[reset, start + 1]], dtype=int)
            if lag > 1 else applied)
    return reset, start, applied, tail


def forecast_matches(actor, words, actions, schedule=None):
    if not isinstance(actor, delayed.Policy):
        return BASE_FORECAST(actor, words, actions)
    roles, lag = actor.role, actor.lag
    if actions.shape[1] < lag or not np.all((words - np.arange(words.shape[1])) % roles.period == roles.offset):
        return False
    readings, contexts = np.divmod(words // roles.period, roles.contexts)
    phases = (np.arange(actions.shape[1]) + roles.offset) % roles.period
    if np.mean((contexts[:, 1:] != contexts[:, :-1])[:, phases != roles.period - 1]) > .01:
        return False
    if schedule is None:
        reset, ages, assigned, after = eligible_windows(actor, actions)
    else:
        records, seed = schedule
        reset, ages, assigned, after = delayed.windows(actions, records, roles, lag, actor.commands)
    if not len(ages):
        return schedule is None
    x, z = np.divmod(readings, actor.factor)
    x, z = ((values - center) / scale for values, center, scale in
            zip((x, z), actor.means, actor.scales, strict=True))
    starts = coded.state_features(x[reset, ages], z[reset, ages])
    tail = actor.eye[after]
    _, model = delayed.features(starts, actor.eye[assigned], tail, lag)
    observed = x[reset, ages + lag]
    if float(np.mean(np.square(model @ actor.weights - observed))) > service.RECHECK_ERROR:
        return False
    if schedule is None:
        return True
    replay = dict(check=np.ones(len(ages), dtype=bool), lag=lag, start=starts, tail=tail,
                  observed=observed, assigned=assigned, context=contexts[reset, ages], weights=actor.weights)
    witness = delayed.evaluate_lag(replay, actor.commands, roles.contexts, seed)
    return witness['supported'] and not witness['placebo']


def examine(trials, reference, commands, seed):
    scout = delayed.Window(commands, f'{seed}:delayed-retention', reference.fallback)
    actor = coded.DeadlineController(scout)
    records = trials.gather(actor, service.PREVIEW, 'public_clock_role_preview')
    sample = service.measurements(records) if len(records) == service.PREVIEW else None
    return (*sample, (scout.records, seed)) if sample is not None and coded.roles(sample[0]) is not None else None


def restore(reference, horizon, rules, *, evidence=False):
    tag, specification, target = rules[0][0]
    if tag == coded.TAG and len(specification) == 8:
        rule = (((delayed.TAG, specification, target), rules[0][1]),)
        return delayed.restore(reference, horizon, rule, evidence=evidence)
    return delayed.BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def nominate(world, reference, capability, cutoff, seed):
    rules, proof = delayed.nominate(world, reference, capability, cutoff, seed, delayed.LAGS)
    if not rules:
        return (), proof
    (_, specification, target), route = rules[0]
    return (((coded.TAG, specification, target), route),), proof


def run(*args, clock_archive, reuse, **kwargs):
    if not clock_archive:
        raise ValueError('the delayed comparison expects the shared monitored live portfolio')
    with patch.multiple(service, examine=examine, forecast_matches=forecast_matches):
        return BASE_RUN(*args, clock_archive=reuse, **kwargs)
