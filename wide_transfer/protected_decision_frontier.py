"""Compute an adaptive protected-probe benchmark for a disclosed finite set of worlds."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

from wide_transfer.decision_separation import probability_matrix


@dataclass(frozen=True)
class Probe:
    cost: int
    likelihood: np.ndarray


@dataclass(frozen=True)
class Frontier:
    oracle_fraction: float
    expected_probe_cost: np.ndarray
    policy: dict


def solve(alternatives, probes, budget, risk=.05, *, conditional=True):
    """Optimize gain, then minimize expected probe cost at the optimal gain.

    Each probe yields an independent reset observation conditional on the world.
    The supplied probe costs are fixed. Probing ends before policy deployment.
    A policy row lists bank release probabilities followed by probe probabilities.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("the charged probe budget must be a nonnegative integer")
    worlds, releases = alternatives.gain.shape
    probes = tuple(probes)
    if any(type(probe.cost) is not int or probe.cost < 1 for probe in probes):
        raise ValueError("each protected experiment needs a positive integer cost")
    laws = [probability_matrix(probe.likelihood, worlds) for probe in probes]
    observation_counts = np.cumsum([0, *(law.shape[1] for law in laws)])
    root = (0,) * observation_counts[-1]
    states = [(root, 0, np.full(worlds, 1 / worlds))]
    index = {root: 0}
    constraints, limits = alternatives.constraints(risk, conditional)
    constraint_worlds = np.arange(len(constraints)) % worlds
    gain_target = np.r_[np.zeros(len(constraints) - worlds), alternatives.oracle_gain]
    flow_rows, flow_columns, flow_values = [], [], []
    choices, coefficients, costs = [], [], []

    def edge(state, column, weight):
        flow_rows.append(state)
        flow_columns.append(column)
        flow_values.append(weight)

    def select(state, action, margins, cost):
        column = len(choices)
        choices.append((state, action))
        coefficients.append(margins)
        costs.append(cost)
        edge(state, column, 1.)
        return column

    for state, (counts, spent, posterior) in enumerate(states):
        # Under a uniform mixture, world-specific occupancy is mixture occupancy times this ratio.
        density = worlds * posterior
        margins = constraints * density[constraint_worlds, None]
        for release in range(releases):
            select(state, release, margins[:, release], np.zeros(worlds))
        for probe_index, (probe, law) in enumerate(zip(probes, laws, strict=True)):
            new_spend = spent + probe.cost
            if new_spend > budget:
                continue
            column = select(state, releases + probe_index, np.zeros(len(constraints)), probe.cost * density)
            for outcome, probability in enumerate(posterior @ law):
                if probability <= 0:
                    continue
                position = observation_counts[probe_index] + outcome
                next_counts = (*counts[:position], counts[position] + 1, *counts[position + 1:])
                if next_counts not in index:
                    index[next_counts] = len(states)
                    states.append((next_counts, new_spend, posterior * law[:, outcome] / probability))
                edge(index[next_counts], column, -probability)

    columns = len(choices)
    flows = csr_matrix((flow_values, (flow_rows, flow_columns)), shape=(len(states), columns + 1))
    starts = np.zeros(len(states))
    starts[0] = 1.
    inequalities = hstack((csr_matrix(np.column_stack(coefficients)), csr_matrix(gain_target[:, None])), format="csr")
    score = np.r_[np.zeros(columns), -1.]
    answer = linprog(score, A_ub=inequalities, b_ub=limits, A_eq=flows, b_eq=starts, bounds=(0., 1.), method="highs")
    if answer.status == 2:
        return None
    if not answer.success:
        raise ValueError(f"could not solve the adaptive protected frontier: {answer.message}")

    optimum = float(answer.x[-1])
    cost_by_world = np.asarray(costs)
    expense = np.r_[cost_by_world.mean(axis=1), 0.]
    bounds = [(0., 1.)] * columns + [(optimum, optimum)]
    answer = linprog(expense, A_ub=inequalities, b_ub=limits, A_eq=flows, b_eq=starts,
                     bounds=bounds, method="highs")
    if not answer.success:
        raise ValueError(f"could not minimize the optimal rule's protected cost: {answer.message}")

    allocation = {}
    for (state, action), mass in zip(choices, answer.x[:-1], strict=True):
        if mass > 0:
            allocation.setdefault(states[state][0], np.zeros(releases + len(probes)))[action] = mass
    policy = {counts: mass / mass.sum() for counts, mass in allocation.items()}
    return Frontier(optimum, answer.x[:-1] @ cost_by_world, policy)
