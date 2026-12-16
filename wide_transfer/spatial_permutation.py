"""Identify the action effects that every compatible spatial permutation agrees on."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class Permutation:
    indices: np.ndarray
    allowed: np.ndarray

    @cached_property
    def identified(self):
        return int(self.allowed.sum()) == len(self.indices)

    def predict(self, observations):
        mapped = observations[..., self.indices]
        if self.identified:
            return mapped, np.ones(observations.shape[:-1], dtype=bool)
        different = mapped[..., :, None] != observations[..., None, :]
        return mapped, ~np.any(different & self.allowed, axis=(-2, -1))


def perfect_matching(edges):
    destinations, sources = linear_sum_assignment(~edges)
    if not edges[destinations, sources].all():
        return None
    owner = np.empty(len(sources), dtype=np.intp)
    owner[sources] = destinations
    # Each edge that can replace a matched edge lies on an alternating cycle.
    _, components = connected_components(csr_matrix(edges[:, sources]), directed=True, connection="strong")
    allowed = edges & (components[:, None] == components[owner][None, :])
    return Permutation(sources, allowed)


def fit_permutation(training, validation, size):
    """Use separate episodes to check whether a shared action transform survives."""
    if min(len(training), len(validation)) < 3:
        return None, "insufficient"
    edges = np.ones((size, size), dtype=bool)
    for before, after in training:
        edges &= after[:, None] == before[None, :]
        if not edges.any(axis=1).all():
            return None, "contradicted_fit"
    if perfect_matching(edges) is None:
        return None, "contradicted_fit"
    for before, after in validation:
        edges &= after[:, None] == before[None, :]
        if not edges.any(axis=1).all():
            return None, "contradicted_check"
    result = perfect_matching(edges)
    return (result, "compatible") if result is not None else (None, "contradicted_check")
