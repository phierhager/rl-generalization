"""Learn compact motion and terminal payoff models from protected control queries."""

from itertools import product
from random import Random

import numpy as np

from wide_transfer.projected_delayed_control import ridge_fit


TAG = 'history_conditioned_feedback'
TRAIN, SELECT, CHECK = slice(None, None, 3), slice(1, None, 3), slice(2, None, 3)
HISTORY_LENGTHS = 1, 2, 3
PLAN_STEPS = 3
BURST_LENGTHS = 1, 2, 3, 5, 8
STATIC_SETPOINTS = -1.2, -.6, 0., .6, 1.2
TRACKING_OFFSETS, TRACKING_SLOPES = (-1., -.5, 0., .5, 1.), (-.9, 0., .9)
MIN_CONTROL_RESPONSE, MAX_RELATIVE_AUTONOMOUS_RESPONSE = .4, .15
PAYOFF_RIDGE, MOTION_RIDGE = .002, .003


class Burst:
    guards, table = {}, {}

    def __init__(self, commands, seed, fallback):
        self.commands, self.fallback = commands, fallback
        self.rng = Random(seed)
        self.representation = self
        self.command, self.remaining = commands[0], 0

    def start(self, _observation):
        self.remaining = 0
        return 0

    def advance(self, age, _command, _observation):
        return age+1

    def action(self, _context, _remaining, abort=False):
        if abort:
            return self.fallback
        if not self.remaining:
            self.command = self.rng.choice(self.commands)
            self.remaining = self.rng.choice(BURST_LENGTHS)
        self.remaining -= 1
        return self.command


def split_words(words, widths):
    coordinates = []
    for width in widths:
        words, component = np.divmod(words, width)
        coordinates.append(component)
    return np.stack((*coordinates, words), axis=-1)


def quadratic(values):
    left, right = np.triu_indices(values.shape[-1])
    return np.concatenate((np.ones((*values.shape[:-1], 1)), values,
                           values[..., left]*values[..., right]), axis=-1)


def motion_features(history, commands):
    latest = history[..., 0, :]
    differences = history[..., 1:, :]-latest[..., None, :]
    shape = latest.shape[:-1]
    return np.concatenate((quadratic(latest), differences.reshape(*shape, -1),
                           commands.reshape(*shape, -1)), axis=-1)


def fit_matrix(features, outcomes, penalty):
    x = features.reshape(-1, features.shape[-1])
    return ridge_fit(x, outcomes.reshape(len(x), -1), penalty)


def factor_error(words, indicators, width):
    component = words % width
    center, scale = np.median(component[TRAIN]), component[TRAIN].std()
    if scale < .5 or len(np.unique(component[TRAIN])) < 4:
        return float('inf')
    scaled = (component-center)/scale
    current, lag = scaled[:, 1:-1], scaled[:, :-2]
    features = np.stack((np.ones_like(current), current, lag, current**2, current*lag, lag**2), axis=-1)
    features = np.concatenate((features, indicators[:, 1:]), axis=-1)
    observation = scaled[:, 2:, None]
    estimate = fit_matrix(features[TRAIN], observation[TRAIN], MOTION_RIDGE)
    return float(np.square(features[SELECT]@estimate-observation[SELECT]).mean())


def temporal_data(observed, indicators, order):
    length, start = observed.shape[1], order-1
    history = np.stack([observed[:, start-lag:length-1-lag] for lag in range(order)], axis=-2)
    commands = np.stack([indicators[:, start-lag:length-1-lag] for lag in range(order)], axis=-2)
    return motion_features(history, commands), observed[:, start+1:]


def fit_dynamics(words, actions, commands):
    if (words.ndim != 2 or words.shape[0] < 9 or words.shape[1] < 6 or words.dtype.kind not in 'iu'
            or words.min() < 0 or actions.shape != (words.shape[0], words.shape[1]-1) or len(commands) < 2):
        return (), dict(model='unsupported_observation')
    indicators = (actions[..., None] == np.asarray(commands)).astype(float)
    pending, widths = words, []
    for _ in range(3):
        if pending.max() < 128:
            break
        error, width = min((factor_error(pending, indicators, width), width) for width in range(3, 129))
        if error > .55:
            return (), dict(model='unverified_factor', widths=widths)
        widths.append(width)
        pending = pending//width
    if not widths or pending.max() >= 128:
        return (), dict(model='unresolved_observation', widths=widths)
    decoded = split_words(words, widths)
    center = decoded[TRAIN].mean(axis=(0, 1))
    scale = decoded[TRAIN].std(axis=(0, 1)).clip(.5)
    measured = (decoded-center)/scale
    fits = []
    for order in HISTORY_LENGTHS:
        features, next_state = temporal_data(measured, indicators, order)
        weights = fit_matrix(features[TRAIN], next_state[TRAIN], MOTION_RIDGE)
        error = np.square(features[SELECT]@weights-next_state[SELECT]).mean()
        fits.append((float(error)+.003*(order-1), order, features, next_state, weights))
    _, order, features, successors, weights = min(fits, key=lambda item: item[0])
    held_error = np.square(features[CHECK]@weights-successors[CHECK]).mean(axis=(0, 1))
    proof = dict(widths=widths, memory=order, forecast_error=held_error.tolist())
    if held_error.max() > .65:
        return (), dict(proof, model='unverified_dynamics')
    lower, upper = np.quantile(measured[TRAIN], [.01, .99], axis=(0, 1))
    command_history = np.broadcast_to(np.eye(len(commands))[:, None, :], (len(commands), order, len(commands)))
    history = np.zeros((len(commands), order, measured.shape[-1]))
    for _ in range(8):
        future = (motion_features(history, command_history)@weights).clip(lower, upper)
        history = np.concatenate((future[:, None, :], history[:, :order-1, :]), axis=1)
    response = np.ptp(history[:, 0, :], axis=0)
    target = int(response.argmin())
    if response[target] >= MAX_RELATIVE_AUTONOMOUS_RESPONSE*max(response):
        target = None
    axes = tuple(int(axis) for axis in np.argsort(-response) if axis != target and response[axis] >= MIN_CONTROL_RESPONSE)
    proof.update(response=response.tolist(), target=target, controlled=axes)
    if not axes:
        return (), dict(proof, model='unverified_control')
    motion = tuple(map(tuple, fit_matrix(features, successors, MOTION_RIDGE)))
    model = (tuple(widths), tuple(commands), tuple(center), tuple(scale), order, motion,
             (tuple(lower), tuple(upper)), int(words.max()))
    return (model, target, axes), dict(proof, model='validated')


def fit_censored(features, payoff):
    positive = payoff > 0.
    if positive.sum() < 6:
        return None
    weights = ridge_fit(features, payoff, PAYOFF_RIDGE)

    def objective(candidate):
        prediction = features@candidate
        residual = np.where(positive, prediction-payoff, np.maximum(prediction, 0.))
        return .5*(residual@residual+PAYOFF_RIDGE*(candidate@candidate))

    for _ in range(80):
        active = positive | (features@weights > 0.)
        direction = ridge_fit(features[active], payoff[active], PAYOFF_RIDGE)-weights
        if np.linalg.norm(direction) < 1e-8:
            break
        before = objective(weights)
        for attempt in range(16):
            candidate = weights+direction/(2**attempt)
            if objective(candidate) < before:
                weights = candidate
                break
        else:
            break
    return weights


def fit_payoff(model, target, trajectories, *, censored):
    if len(trajectories) < 9 or len({len(words) for words, _ in trajectories}) != 1:
        return (), dict(model='incomplete_payoff')
    widths, _, center, scale, *_ = model
    words, returns = zip(*trajectories, strict=True)
    observed = (split_words(np.asarray(words), widths)-np.asarray(center))/np.asarray(scale)
    following = observed[:, 1:].copy()
    if target is not None:
        following[..., target] = observed[:, :-1, target]
    features, payoff = quadratic(following), np.asarray(returns)

    def fit(design, values):
        return fit_censored(design, values) if censored else ridge_fit(design, values, PAYOFF_RIDGE)

    candidates = []
    horizon = features.shape[1]
    for start in (0, horizon//10, horizon//5, horizon//3):
        design = features[:, start:].mean(axis=1)
        weights = fit(design[TRAIN], payoff[TRAIN])
        if weights is not None:
            error = float(np.square(np.maximum(design[SELECT]@weights, 0.)-payoff[SELECT]).mean())
            candidates.append((error, start, design, weights))
    if not candidates:
        return (), dict(model='incomplete_payoff', positive=int((payoff > 0.).sum()))
    _, start, design, weights = min(candidates, key=lambda item: item[0])
    holdout = float(np.square(np.maximum(design[CHECK]@weights, 0.)-payoff[CHECK]).mean())
    baseline = float(np.square(payoff[CHECK]-payoff[TRAIN].mean()).mean())
    ratio = holdout/baseline if baseline else None
    proof = dict(start=start, ratio=ratio, positive=int((payoff > 0.).sum()))
    if ratio is None or ratio > .75:
        return (), dict(proof, model='unverified_payoff')
    return tuple(fit(design, payoff)), dict(proof, model='validated')


def directed_candidates(model, target, axes):
    goals = tuple((offset, 0.) for offset in STATIC_SETPOINTS) if target is None else tuple(
        product(TRACKING_OFFSETS, TRACKING_SLOPES))
    return tuple((model, target, axis, goal, ()) for axis, goal in product(axes, goals))


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        model, self.target, self.axis, self.goal, payoff = specification
        self.representation = self
        self.reference, self.fallback, self.evidence = reference, reference.fallback, evidence
        (self.widths, self.commands, center, scale, self.order, motion, bounds, self.limit) = model
        self.center, self.scale, self.motion, self.lower, self.upper = map(np.asarray, (center, scale, motion, *bounds))
        self.payoff = np.asarray(payoff)
        self.lookup = {command: index for index, command in enumerate(self.commands)}
        self.indicators = np.eye(len(self.commands))
        self.plans = np.asarray(tuple(product(range(len(self.commands)), repeat=PLAN_STEPS)))

    def read(self, observation):
        word = observation[0] if self.evidence else observation
        state = (tuple((split_words(word, self.widths)-self.center)/self.scale)
                 if type(word) is int and 0 <= word <= self.limit*1.6 else None)
        return word, state

    def start(self, observation):
        word, state = self.read(observation)
        return self.reference.representation.start(word), (state,)*self.order, (None,)*(self.order-1)

    def advance(self, context, command, observation):
        reference, history, previous = context
        word, state = self.read(observation)
        return (self.reference.representation.advance(reference, command, word),
                (state, *history[:-1]), (self.lookup.get(command), *previous)[:self.order-1])

    def utility(self, state, history):
        if self.payoff.size:
            value = state.copy()
            if self.target is not None:
                value[:, self.target] = history[:, 0, self.target]
            return quadratic(value)@self.payoff
        offset, slope = self.goal
        setpoint = offset if self.target is None else offset+slope*state[:, self.target]
        return -np.square(state[:, self.axis]-setpoint)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        reference, states, past = context
        if any(state is None for state in states):
            return self.reference.action(reference, remaining)
        count = len(self.plans)
        history = np.broadcast_to(states, (count, self.order, len(self.center)))
        previous = np.zeros((count, self.order-1, len(self.commands)))
        for index, action in enumerate(past):
            if action is not None:
                previous[:, index] = self.indicators[action]
        score = np.zeros(count)
        for step in range(PLAN_STEPS):
            commands = np.concatenate((self.indicators[self.plans[:, step]][:, None, :], previous), axis=1)
            following = (motion_features(history, commands)@self.motion).clip(self.lower, self.upper)
            score += .90**step*self.utility(following, history)
            history = np.concatenate((following[:, None, :], history[:, :self.order-1, :]), axis=1)
            previous = commands[:, :self.order-1]
        return self.commands[self.plans[score.argmax(), 0]]
