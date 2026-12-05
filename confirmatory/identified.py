"""Finite-horizon planning with explicit, identifiable structural dynamics."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaln, xlog1py, xlogy

from frontier import ALPHA, MIN_GAIN
from .benchmarks import BRANCH_ALLOWANCE, BRANCH_GRID, branch_destination, reset_grid
from .learner import branch_counts


GRID_X = np.linspace(-1.75, 1.75, 72)
GRID_V = np.linspace(-2.0, 2.0, 83)
ACTIONS = np.linspace(-1.0, 1.0, 9)
BONUSES = (0.0, 0.025, 0.05, 0.10)
OBS_TOL = 1e-8
ROUNDING_PAD = 1e-11


def bernoulli_sequence_interval(successes, count):
    """Invert a Jeffreys-mixture likelihood ratio with simultaneous stream coverage."""
    if not count:
        return 0.0, 1.0
    evidence = betaln(successes + 0.5, count - successes + 0.5) - betaln(0.5, 0.5)
    estimate = successes / count
    threshold = np.log(4 / ALPHA)

    def exceed(probability):
        return evidence - xlogy(successes, probability) - xlog1py(count - successes, -probability) - threshold

    low = brentq(exceed, 0.0, estimate) if successes else 0.0
    high = brentq(exceed, estimate, 1.0) if successes < count else 1.0
    return low, high


def branch_parameter_set(log):
    successes, counts = branch_counts(log)
    lower, upper = [], []
    for action in range(2):
        direct, source = (bernoulli_sequence_interval(successes[ctx, action], counts[ctx, action])
                          for ctx in range(2))
        lo = max(direct[0], source[0] - BRANCH_ALLOWANCE)
        hi = min(direct[1], source[1] + BRANCH_ALLOWANCE)
        candidates = BRANCH_GRID[(lo - 1e-12 <= BRANCH_GRID) & (BRANCH_GRID <= hi + 1e-12)]
        if not len(candidates):
            return None
        lower.append(float(candidates.min()))
        upper.append(float(candidates.max()))
    return np.array(lower), np.array(upper)


@dataclass(frozen=True)
class Route:
    actions: tuple[int, ...]
    lower_gain: float
    lower_mass: float


def branching_routes(probabilities, horizon, max_moves):
    """Optimize the order of supported primitives at each count and key state."""
    if probabilities is None:
        return []
    left, right = probabilities
    current = {(0, False): (0.0, ())}
    routes = []
    for moves in range(max_moves):
        following = {}
        for (left_count, key), (mass, actions) in current.items():
            right_count = moves - left_count
            survival = left ** left_count * right ** right_count
            lane = (right_count - left_count) % 4
            for action, probability in ((1, left), (2, right)):
                # Failure ends the route, so the mass of its next action is its prefix survival.
                destination = branch_destination(lane + 4 * key, action)
                next_left_count = left_count + (action == 1)
                state = next_left_count, destination >= 4
                route = actions + (action,)
                next_mass = mass + survival / horizon
                prior = following.get(state)
                if prior is None or next_mass > prior[0]:
                    following[state] = next_mass, route
                if destination == 7:
                    lower_gain = survival * probability - 0.4
                    if lower_gain >= MIN_GAIN:
                        routes.append(Route(route, lower_gain, next_mass))
        current = following
    return routes


@dataclass(frozen=True)
class Parameters:
    """Coefficients and coordinate radii for the declared deterministic template."""

    values: tuple[float, ...]
    radii: tuple[float, ...]


def least_squares_box(design, outcome):
    if len(design) < design.shape[1]:
        return None
    inverse = np.linalg.pinv(design)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    point = inverse @ outcome
    maximum_error = OBS_TOL * np.sqrt(len(design))
    if np.linalg.norm(design @ point - outcome) > maximum_error:
        return None
    radius = np.linalg.norm(inverse, axis=1) * maximum_error + ROUNDING_PAD
    return point, radius


def continuous_parameters_from_log(log):
    """Identify the target response from recorded, unsaturated transitions."""
    velocity = log.successors[:, 1]
    if np.any(np.abs(log.successors[:, 0] - log.states[:, 0] - 0.2 * velocity) > OBS_TOL):
        return None
    if np.any((np.abs(log.successors[:, 0]) > 1.75) != log.terminated):
        return None
    uncensored = np.abs(velocity) < 2.0 - OBS_TOL
    source = log.source.astype(bool)
    dynamics = np.column_stack((log.states[:, 1], log.actions * ~source, log.actions * source))
    fit = least_squares_box(dynamics[uncensored], velocity[uncensored])
    usable = (~log.terminated) & (log.rewards > OBS_TOL)
    reward_design = np.column_stack((log.successors[:, 0] ** 2, log.actions ** 2))
    reward_fit = least_squares_box(reward_design[usable], 1.0 - log.rewards[usable])
    if fit is None or reward_fit is None:
        return None
    point, rad = fit
    reward, reward_rad = reward_fit
    predicted_velocity = np.clip(dynamics @ point, -2.0, 2.0)
    predicted_reward = np.where(log.terminated, 0.0, np.clip(1.0 - reward_design @ reward, 0.0, 1.0))
    if np.any(np.abs(predicted_velocity - velocity) > 10 * OBS_TOL):
        return None
    if np.any(np.abs(predicted_reward - log.rewards) > 10 * OBS_TOL):
        return None
    return Parameters(tuple(np.concatenate((point[:2], reward))), tuple(np.concatenate((rad[:2], reward_rad))))


def grid_coordinates(states):
    x = np.rint((states[..., 0] - GRID_X[0]) / (GRID_X[1] - GRID_X[0])).astype(int)
    v = np.rint((states[..., 1] - GRID_V[0]) / (GRID_V[1] - GRID_V[0])).astype(int)
    return np.clip(x, 0, len(GRID_X) - 1), np.clip(v, 0, len(GRID_V) - 1)


def native_step(states, actions, parameters):
    damping, gain, position_cost, action_cost = parameters
    v = np.clip(damping * states[..., 1] + gain * actions, -2.0, 2.0)
    x = states[..., 0] + 0.2 * v
    failed = np.abs(x) > 1.75
    reward = np.where(failed, 0.0, np.clip(1.0 - position_cost * x ** 2 - action_cost * actions ** 2, 0.0, 1.0))
    return np.stack((x, v), axis=-1), reward, failed


@lru_cache(maxsize=32)
def native_table(parameters, horizon, bonus):
    """Propose a table in native coordinates, then certify it on continuous states."""
    x, v = np.meshgrid(GRID_X, GRID_V, indexing="ij")
    states = np.stack((x, v), axis=-1)
    successor, reward, failed = native_step(states[..., None, :], ACTIONS, parameters)
    next_x, next_v = grid_coordinates(successor)
    reward += bonus * (np.abs(ACTIONS) > 0.5)
    value = np.zeros(x.shape)
    table = np.empty((horizon, *x.shape), dtype=np.uint8)
    for time in reversed(range(horizon)):
        score = reward + np.where(failed, 0.0, value[next_x, next_v])
        table[time] = score.argmax(axis=-1)
        value = score.max(axis=-1)
    table.flags.writeable = False
    return table


def policy_table(plan, horizon):
    table = native_table(tuple(plan["parameters"]), horizon, plan["bonus"])
    if hashlib.sha256(table.tobytes()).hexdigest() != plan["table_sha256"]:
        raise ValueError("Regenerated native policy differs from the frozen table")
    return table


def interval_action(encoding, behavior, lower, upper, table):
    midpoint = (lower + upper) / 2
    if table is not None:
        action = table[grid_coordinates(midpoint)]
        lx, lv = grid_coordinates(lower)
        hx, hv = grid_coordinates(upper)
        stable = (lx == hx) & (lv == hv)
        for i in np.flatnonzero(~stable):
            stable[i] = np.all(table[lx[i]:hx[i] + 1, lv[i]:hv[i] + 1] == action[i])
        return action, stable
    choice = encoding.states(midpoint)
    action = behavior[choice]
    center = (midpoint - encoding.location) / encoding.scale
    radius = (upper - lower) / (2 * encoding.scale)
    squared = ((center[:, None] - encoding.centers[None]) ** 2).sum(axis=-1)
    margin = squared - squared[np.arange(len(center)), choice, None]
    loss = 2 * np.einsum("bsi,bi->bs", np.abs(encoding.centers[None] - encoding.centers[choice, None]), radius)
    stable = np.all((behavior[None] == action[:, None]) | (margin > loss + ROUNDING_PAD), axis=-1)
    return action, stable


def interval_product(low_a, high_a, low_b, high_b):
    products = np.array([low_a * low_b, low_a * high_b, high_a * low_b, high_a * high_b])
    return products.min(axis=0), products.max(axis=0)


def native_bounds(parameters, encoding, behavior, horizon, table=None, prefix=0):
    """Enclose returns of the frozen policy for every coefficient in the box."""
    point = np.array(parameters.values)
    radius = np.array(parameters.radii)
    d_lo, g_lo, x_cost_lo, a_cost_lo = point - radius
    d_hi, g_hi, x_cost_hi, a_cost_hi = point + radius
    x_cost_lo, a_cost_lo = max(0.0, x_cost_lo), max(0.0, a_cost_lo)
    starts = reset_grid()
    lower = starts.copy()
    upper = lower.copy()
    active = np.ones(len(starts), dtype=bool)
    low_return, high_return, low_mass = np.zeros((3, len(starts)))
    for time in range(horizon):
        policy = table[time] if table is not None and time < prefix else None
        action_ids, stable = interval_action(encoding, behavior, lower, upper, policy)
        ambiguous = active & ~stable
        high_return[ambiguous] += horizon - time
        active &= stable
        actions = ACTIONS[action_ids]
        if policy is not None:
            reference_ids, reference_stable = interval_action(encoding, behavior, lower, upper, None)
            low_mass += active & reference_stable & (action_ids != reference_ids) & (np.abs(actions) > 0.5)
        low_d, high_d = interval_product(d_lo, d_hi, lower[:, 1], upper[:, 1])
        low_g, high_g = interval_product(g_lo, g_hi, actions, actions)
        low_v = np.clip(low_d + low_g - ROUNDING_PAD, -2.0, 2.0)
        high_v = np.clip(high_d + high_g + ROUNDING_PAD, -2.0, 2.0)
        low_x = lower[:, 0] + 0.2 * low_v - ROUNDING_PAD
        high_x = upper[:, 0] + 0.2 * high_v + ROUNDING_PAD
        failure = (high_x < -1.75) | (low_x > 1.75)
        maybe_failure = (low_x < -1.75) | (high_x > 1.75)
        ambiguous = active & maybe_failure & ~failure
        high_return[ambiguous] += horizon - time
        active &= ~maybe_failure
        max_abs = np.maximum(np.abs(low_x), np.abs(high_x))
        min_abs = np.where(low_x * high_x <= 0.0, 0.0, np.minimum(np.abs(low_x), np.abs(high_x)))
        low_return += active * np.clip(1 - x_cost_hi * max_abs ** 2 - a_cost_hi * actions ** 2 - ROUNDING_PAD, 0, 1)
        high_return += active * np.clip(1 - x_cost_lo * min_abs ** 2 - a_cost_lo * actions ** 2 + ROUNDING_PAD, 0, 1)
        lower = np.column_stack((low_x, low_v))
        upper = np.column_stack((high_x, high_v))
    return float(low_return.mean() / horizon), float(high_return.mean() / horizon), float(low_mass.mean() / horizon)


def native_candidates(parameters, fit, horizon, prefix, reference_upper):
    if parameters is None or prefix == 0:
        return []
    planning_parameters = tuple(round(value, 6) for value in parameters.values)
    proposals = []
    for bonus in BONUSES:
        table = native_table(planning_parameters, horizon, bonus)
        lower, _, mass = native_bounds(parameters, fit.encoding, fit.behavior, horizon, table, prefix)
        lower_gain = lower - reference_upper
        if lower_gain >= MIN_GAIN:
            proposals.append(dict(parameters=planning_parameters, prefix=prefix, bonus=bonus,
                                  lower_gain=lower_gain, lower_mass=mass,
                                  table_sha256=hashlib.sha256(table.tobytes()).hexdigest()))
    return proposals
