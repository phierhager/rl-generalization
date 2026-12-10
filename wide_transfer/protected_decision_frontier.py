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
    paid_losses: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Frontier:
    oracle_fraction: float
    expected_probe_cost: np.ndarray
    paid_harm: np.ndarray
    total_harm: np.ndarray
    policy: dict


def solve(alternatives, probes, budget, risk=.05, *, conditional=True):
    """Optimize gain, then minimize expected probe cost at the optimal gain.

    Each probe yields an independent reset observation conditional on the world.
    The supplied probe costs are fixed. An observed paid loss ends the run and
    spends part of the same unconditional harm budget as a harmful deployment.
    A policy row lists bank release probabilities followed by probe probabilities.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("the charged probe budget must be a nonnegative integer")
    worlds, releases = alternatives.gain.shape
    probes = tuple(probes)
    if any(type(probe.cost) is not int or probe.cost < 1 for probe in probes):
        raise ValueError("each protected experiment needs a positive integer cost")
    laws = [probability_matrix(probe.likelihood, worlds) for probe in probes]
    if any(type(outcome) is not int or not 0 <= outcome < law.shape[1]
           for probe, law in zip(probes, laws, strict=True) for outcome in probe.paid_losses):
        raise ValueError("a paid loss must identify an observable outcome of its probe")
    losses = [law[:, sorted(probe.paid_losses)].sum(axis=1) for probe, law in zip(probes, laws, strict=True)]
    observation_counts = np.cumsum([0, *(law.shape[1] for law in laws)])
    root = (0,) * observation_counts[-1]
    states = [(root, 0, np.full(worlds, 1 / worlds), np.ones(worlds, dtype=bool))]
    index = {root: 0}
    constraints, limits = alternatives.constraints(risk, conditional)
    constraint_worlds = np.arange(len(constraints)) % worlds
    gain_target = np.r_[np.zeros(len(constraints) - worlds), alternatives.oracle_gain]
    forbidden = alternatives.excluded_releases(risk, conditional)
    flow_rows, flow_columns, flow_values = [], [], []
    choices, coefficients, costs, paid = [], [], [], []

    def edge(state, column, weight):
        flow_rows.append(state)
        flow_columns.append(column)
        flow_values.append(weight)

    def select(state, action, margins, cost, loss):
        column = len(choices)
        choices.append((state, action))
        coefficients.append(margins)
        costs.append(cost)
        paid.append(loss)
        edge(state, column, 1.)
        return column

    for state, (counts, spent, posterior, support) in enumerate(states):
        # Under a uniform mixture, world-specific occupancy is mixture occupancy times this ratio.
        density = worlds * posterior
        margins = constraints * density[constraint_worlds, None]
        for release in np.flatnonzero(~(support @ forbidden)):
            select(state, release, margins[:, release], np.zeros(worlds), np.zeros(worlds))
        for probe_index, (probe, law, loss) in enumerate(zip(probes, laws, losses, strict=True)):
            new_spend = spent + probe.cost
            if new_spend > budget:
                continue
            incurred = loss * density
            spending = np.r_[incurred, np.zeros(len(constraints) - worlds)]
            column = select(state, releases + probe_index, spending, probe.cost * density, incurred)
            for outcome, probability in enumerate(posterior @ law):
                if probability <= 0 or outcome in probe.paid_losses:
                    continue
                position = observation_counts[probe_index] + outcome
                next_counts = (*counts[:position], counts[position] + 1, *counts[position + 1:])
                if next_counts not in index:
                    index[next_counts] = len(states)
                    compatible = support & (law[:, outcome] > 0)
                    states.append((next_counts, new_spend, posterior * law[:, outcome] / probability, compatible))
                edge(index[next_counts], column, -probability)

    columns = len(choices)
    if not columns:
        return None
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
    total = inequalities[:worlds] @ answer.x
    return Frontier(optimum, answer.x[:-1] @ cost_by_world, answer.x[:-1] @ np.asarray(paid), total, policy)
