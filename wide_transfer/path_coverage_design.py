"""Allocate logging episodes to decision-relevant paths per interaction."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class PathCoverageDesign:
    weights: tuple[float, ...]
    logging_probabilities: tuple[float, ...]
    cost_per_episode: float
    minimum_rate: float


def allocate(compatibility, costs, required):
    """Maximize the smallest weighted path coverage per charged interaction.

    Each row records which frozen logging policies can replay a relevant
    command path. A positive requirement supplies its relative evidence
    target. Costs are fixed values per episode or conservative upper bounds.
    Evaluate subsequent return certificates on independent logged episodes.
    """
    matches = np.asarray(compatibility)
    costs, required = (np.asarray(values, dtype=float) for values in (costs, required))
    if (matches.ndim != 2 or not matches.size or matches.dtype.kind != 'b'
            or costs.shape != (matches.shape[1],) or required.shape != (matches.shape[0],)
            or not np.all(np.isfinite(costs) & (costs > 0.))
            or not np.all(np.isfinite(required) & (required > 0.))):
        raise ValueError('provide a Boolean path-by-policy table and positive costs and requirements')
    columns = matches.shape[1]
    limits = np.column_stack((-matches.astype(float), required))
    objective = np.zeros(columns + 1)
    objective[-1] = -1.
    solution = linprog(objective, A_ub=limits, b_ub=np.zeros(matches.shape[0]),
                       A_eq=[np.r_[costs, 0.]], b_eq=[1.], bounds=(0., None), method='highs')
    if not solution.success:
        raise ValueError(f'could not allocate the frozen logging bank: {solution.message}')
    counts = np.maximum(solution.x[:-1], 0.)
    weights = counts / counts.sum()
    probabilities = matches @ weights
    episode_cost = float(costs @ weights)
    rate = float(np.min(probabilities / (episode_cost * required)))
    return PathCoverageDesign(tuple(weights.tolist()), tuple(probabilities.tolist()), episode_cost, rate)
