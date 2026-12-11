"""Check a randomized policy label conditional on the commands it executed."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AssignmentCheck:
    draws: int
    informative_draws: int
    observed: int
    expected: float
    lower_tail: float
    upper_tail: float
    two_sided: float


def check_counts(observed, probabilities):
    """Test independently randomized indicators with known conditional probabilities."""
    observed, probability = (np.asarray(value) for value in (observed, probabilities))
    if (observed.ndim != 1 or observed.dtype.kind != 'b' or probability.shape != observed.shape
            or not np.all((0. <= probability) & (probability <= 1.))):
        raise ValueError('provide a conditional probability for each Boolean observation')
    seen = int(observed.sum())
    forced = int(np.count_nonzero(probability == 1.))
    uncertain = probability[(probability > 0.) & (probability < 1.)]
    distribution = np.array([1.])
    for chance in uncertain:
        distribution = np.convolve(distribution, (1. - chance, chance))
    threshold = seen - forced
    lower = min(1., float(distribution[:max(threshold + 1, 0)].sum()))
    upper = min(1., float(distribution[max(threshold, 0):].sum()))
    return AssignmentCheck(len(observed), len(uncertain), seen, float(probability.sum()), lower, upper,
                           min(1., 2. * min(lower, upper)))


def check(assigned, compatible, weights, group, selected=None):
    """Test the declared randomization on observed compatible trajectories.

    The complete paths may include outcomes. A selected subset may depend on
    those paths and their outcomes. The group and subset must not use the
    realized policy labels. On independent draws with a common outcome law
    for compatible loggers, labels have the declared mixture renormalized
    over each path's compatible policies.
    """
    assigned, compatible, weights, group = (np.asarray(value) for value in (assigned, compatible, weights, group))
    if (compatible.ndim != 2 or not compatible.size or compatible.dtype.kind != 'b'
            or weights.shape != (compatible.shape[1],) or group.shape != weights.shape or group.dtype.kind != 'b'
            or not np.all(np.isfinite(weights) & (weights >= 0.)) or not np.isclose(weights.sum(), 1., rtol=0., atol=1e-12)
            or assigned.shape != (len(compatible),) or assigned.dtype.kind not in 'iu'
            or not np.all((assigned >= 0) & (assigned < len(weights)))):
        raise ValueError('provide observed labels, a compatible path table, and a normalized frozen mixture')
    if not np.all(compatible[np.arange(len(assigned)), assigned] & (weights[assigned] > 0.)):
        raise ValueError('an observed command path conflicts with its declared randomized policy')
    keep = np.ones(len(assigned), dtype=bool) if selected is None else np.asarray(selected)
    if keep.shape != assigned.shape or keep.dtype.kind != 'b':
        raise ValueError('provide one Boolean outcome selection per logged trajectory')

    paths = compatible[keep]
    total = paths @ weights
    mass = paths @ (weights * group)
    probability = np.minimum(1., mass / total)
    return check_counts(group[assigned[keep]], probability)
