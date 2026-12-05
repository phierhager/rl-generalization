"""Evaluate frozen policy tables. Training does not import the true dynamics here."""

import numpy as np

from .benchmarks import (
    BRANCH_TERMINAL, branch_parameters, branch_transition, continuous_parameters, continuous_step,
    public_corpus, reset_grid, reset_seeds,
)


def tabular(tables, seed, world, coverage, nominal):
    horizon = tables.shape[1]
    dynamics = branch_transition(branch_parameters(seed, world))
    occupancy = np.zeros((len(tables), 9))
    occupancy[:, 2 if world == "shifted_start" else 0] = 1.0
    exposure = np.zeros(len(tables))
    shift = np.zeros(len(tables))
    indices = np.arange(9)[None, :]
    first_step_error = None
    for time in range(horizon):
        actions = tables[:, time]
        if coverage == 0.0:
            exposure += np.sum(occupancy * (indices != 8) * (actions != 0) * (actions != actions[0]), axis=-1)
        shift += np.sum(np.abs(occupancy - occupancy[0]), axis=-1) / 2
        selected = dynamics[indices, actions]
        if time == 0:
            predicted = nominal[indices, actions]
            first_step_error = np.sum(occupancy * np.sum(np.abs(predicted - selected), axis=-1) / 2, axis=-1)
        occupancy = np.einsum("bi,bij->bj", occupancy, selected)
    return occupancy @ BRANCH_TERMINAL, exposure / horizon, shift / horizon, first_step_error


def continuous(tables, encoding, seed, world, coverage, nominal):
    horizon = tables.shape[1]
    initial = reset_grid(shifted=world == "shifted_start")
    starts = len(initial)
    states = np.broadcast_to(initial, (len(tables), starts, 2)).copy()
    active = np.ones(states.shape[:2], dtype=bool)
    returns = np.zeros(len(tables))
    exposure = np.zeros(len(tables))
    shift = np.zeros(len(tables))
    policies = np.arange(len(tables))[:, None]
    damping, gain = continuous_parameters(seed, world)
    first_step_error = None
    for time in range(horizon):
        encoded = encoding.states(states)
        indices = np.where(active, encoded, len(encoding.centers) - 1)
        occupation = np.eye(len(encoding.centers))[indices].mean(axis=1)
        shift += np.sum(np.abs(occupation - occupation[0]), axis=-1) / 2
        actions = tables[policies, time, indices]
        reference = tables[0, time, indices]
        controls = encoding.actions[actions]
        if coverage == 0.0:
            exposure += np.mean(active & (actions != reference) & (np.abs(controls) > 0.5), axis=-1)
        states, rewards, failure = continuous_step(states, controls, damping, gain)
        returns += np.mean(np.where(active, rewards, 0.0), axis=-1)
        active &= ~failure
        if time == 0:
            destinations = np.where(active, encoding.states(states), len(encoding.centers) - 1)
            predicted_probability = nominal[indices, actions, destinations]
            first_step_error = (1.0 - predicted_probability).mean(axis=-1)
    return returns / horizon, exposure / horizon, shift / horizon, first_step_error


def pendulum(tables, encoding, split, nominal, experiment="confirmatory"):
    dataset, _, _ = public_corpus()
    env = dataset.recover_environment(eval_env=True)
    horizon = tables.shape[1]
    returns = np.zeros(len(tables))
    exposure = np.zeros(len(tables))
    errors = np.zeros(len(tables))
    # Track inactive time in the final bin, exactly as for the controlled families.
    occupancy = np.zeros((len(tables), horizon, len(encoding.centers)), dtype=np.int16)
    seeds = reset_seeds(split, experiment)
    try:
        for policy, table in enumerate(tables):
            for seed in seeds:
                observation, _ = env.reset(seed=seed)
                for time in range(horizon):
                    state = encoding.state(observation)
                    occupancy[policy, time, state] += 1
                    action = int(table[time, state])
                    exposure[policy] += action != tables[0, time, state] and encoding.rare[state, action]
                    observation, reward, terminated, truncated, _ = env.step(
                        np.array([encoding.actions[action]], dtype=np.float32)
                    )
                    returns[policy] += reward
                    if time == 0:
                        destination = len(encoding.centers) - 1 if terminated else encoding.state(observation)
                        errors[policy] += 1.0 - nominal[state, action, destination]
                    if terminated or truncated:
                        occupancy[policy, time + 1:, -1] += 1
                        break
    finally:
        env.close()
    scale = horizon * len(seeds)
    shift = np.abs(occupancy - occupancy[0]).sum(axis=(1, 2)) / (2 * scale)
    return returns / scale, exposure / scale, shift, errors / len(seeds)
