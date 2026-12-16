"""Validate and plan in numeric fields inferred from public transition evidence."""

import numpy as np


WIDTHS = range(4, 49)
TRANSITION_ERROR = .15
RETURN_ERROR_RATIO = .50
TRAIN = slice(0, None, 2)
SELECT = slice(1, None, 4)
CHECK = slice(3, None, 4)


def coordinates(readings, width):
    first, second = np.divmod(readings, width)
    return np.stack((first, second), axis=-1).astype(float)


def motion_features(state):
    x, y = np.moveaxis(state, -1, 0)
    return np.stack((np.ones_like(x), x, y, x*y), axis=-1)


def outcome_features(state):
    x, y = np.moveaxis(state, -1, 0)
    return np.stack((np.ones_like(x), x, y, x*x, y*y), axis=-1)


def ridge_fit(design, targets, penalty):
    gram = design.T @ design
    gram.flat[::len(gram) + 1] += penalty
    return np.linalg.solve(gram, design.T @ targets)


def dynamics_fit(design, successor, cohort):
    features = design[cohort].reshape(-1, design.shape[-1])
    targets = successor[cohort].reshape(-1, 2)
    return ridge_fit(features, targets, .01)


def select_projection(readings, prior_action):
    candidates = []
    for width in WIDTHS:
        fields = coordinates(readings, width)
        flat = fields[TRAIN].reshape(-1, 2)
        center, scale = flat.mean(axis=0), flat.std(axis=0)
        if float(scale.min()) < .4:
            continue
        state = (fields - center) / scale
        design = np.concatenate((motion_features(state[:, 1:-1]), prior_action), axis=2)
        successor = state[:, 2:]
        weights = dynamics_fit(design, successor, TRAIN)
        error = float(np.mean((design[SELECT] @ weights - successor[SELECT])**2))
        candidates.append((error, width, center, scale, design, successor, state, weights))
    return min(candidates, key=lambda item: item[0], default=None)


def select_credit(state, returns):
    actions = state.shape[1] - 1
    windows = (0, actions // 4, actions // 2)
    candidates = []
    for start in windows:
        design = outcome_features(state[:, start:]).mean(axis=1)
        weights = ridge_fit(design[TRAIN], returns[TRAIN], .00001)
        error = float(np.mean((design[SELECT] @ weights - returns[SELECT])**2))
        candidates.append((error, start, design, weights))
    return min(candidates, key=lambda item: item[0])


def fit(evidence, commands):
    readings = np.array([row[0] for row in evidence])
    actions = np.array([row[1] for row in evidence])
    returns = np.array([row[2] for row in evidence])
    prior_action = (actions[:, :-1, None] == commands).astype(float)
    proposal = select_projection(readings, prior_action)
    if proposal is None:
        return (), dict(projection='unavailable')
    _, width, center, scale, design, successor, state, motion = proposal
    motion_error = float(np.mean((design[CHECK] @ motion - successor[CHECK])**2))
    _, start, occupancy, reward = select_credit(state, returns)
    reward_error = float(np.mean((occupancy[CHECK] @ reward - returns[CHECK])**2))
    constant = float(np.mean((returns[TRAIN].mean() - returns[CHECK])**2))
    ratio = reward_error / constant if constant > 1e-12 else None
    accepted = motion_error <= TRANSITION_ERROR and ratio is not None and ratio <= RETURN_ERROR_RATIO
    details = dict(projection='validated' if accepted else 'validation_failed', width=width,
                   credit_start=start, transition_error=motion_error, return_error_ratio=ratio)
    if not accepted:
        return (), details

    transition = dynamics_fit(design, successor, slice(None))
    reward = ridge_fit(occupancy, returns, .00001)
    maximum = int(readings.max()) + 2*width
    return action_table(commands, width, center, scale, transition, reward, maximum), details


def action_table(commands, width, center, scale, transition, reward, maximum):
    """Choose the best predicted command after its first effect."""
    normalized = (coordinates(np.arange(maximum + 1), width) - center) / scale
    options = np.eye(len(commands))
    table = []
    for previous, assigned in zip(commands, options, strict=True):
        inherited = np.broadcast_to(assigned, (len(normalized), len(commands)))
        one_step = np.column_stack((motion_features(normalized), inherited)) @ transition
        features = motion_features(one_step)
        values = []
        for option in options:
            indicator = np.broadcast_to(option, (len(normalized), len(commands)))
            two_step = np.column_stack((features, indicator)) @ transition
            values.append(outcome_features(two_step) @ reward)
        choices = np.array(values).argmax(axis=0)
        table.extend(((reading, previous), commands[index]) for reading, index in enumerate(choices))
    return tuple(sorted(table))
