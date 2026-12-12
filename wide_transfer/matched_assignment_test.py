"""Check a randomized policy label conditional on the commands it executed."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.stats import binom

from online_study.learning import BET_FRACTIONS


@dataclass(frozen=True)
class AssignmentCheck:
    draws: int
    informative_draws: int
    observed: int
    expected: float
    lower_tail: float
    upper_tail: float
    two_sided: float


@dataclass(frozen=True)
class SequentialAssignmentCheck:
    draws: int
    informative_draws: int
    observed: int
    expected: float
    first_rejection: int | None
    max_log_e: float


def check_sequential(observed, probabilities, selected=None, *, alpha=.05):
    """Check conditional label probabilities when later weights can depend on earlier labels.

    Probabilities may depend on the previous trials and on the current
    trajectory under the common-outcome law. The selection mask may depend
    on the current trajectory, with the current label withheld.
    """
    observed, probabilities = (np.asarray(value) for value in (observed, probabilities))
    if (observed.ndim != 1 or observed.dtype.kind != 'b' or probabilities.shape != observed.shape
            or not np.all((0. <= probabilities) & (probabilities <= 1.))
            or not 0. < alpha < 1.):
        raise ValueError('provide one valid conditional probability per observed Boolean label')
    kept = np.ones(len(observed), dtype=bool) if selected is None else np.asarray(selected)
    if kept.shape != observed.shape or kept.dtype.kind != 'b':
        raise ValueError('provide a label-blind mask for the recorded trials')
    informative = kept & (probabilities > 0.) & (probabilities < 1.)
    center = (observed - probabilities) * kept
    bets = np.concatenate((BET_FRACTIONS, -BET_FRACTIONS))
    products = np.cumsum(np.log1p(center[:, None] * bets), axis=0)
    levels = np.logaddexp.reduce(products, axis=1) - log(len(bets))
    crossing = np.flatnonzero(levels >= -log(alpha))
    first = int(crossing[0]) + 1 if crossing.size else None
    return SequentialAssignmentCheck(int(kept.sum()), int(informative.sum()), int(observed[kept].sum()),
                                     float(probabilities[kept].sum()), first, float(max(levels, default=0.)))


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


def selected_loss_power(draws, shared, first_risk, second_risk, *, alpha=.05):
    """Exact power for a fixed equal-weight, label-blind loss-subset check.

    Each draw has probability shared of following the same command path
    under either label. On those paths the two label-specific loss risks
    are held fixed and resets are independent.
    """
    if (type(draws) is not int or draws < 1 or not 0. <= shared <= 1.
            or not 0. <= first_risk <= 1. or not 0. <= second_risk <= 1. or not 0. < alpha < 1.):
        raise ValueError('provide a positive trial count and valid selection and loss probabilities')
    if shared == 0. or first_risk + second_risk == 0.:
        return 0.
    selected_probability = shared * (first_risk + second_risk) / 2.
    selected_label_probability = second_risk / (first_risk + second_risk)
    selected = np.arange(draws + 1)
    cutoff = binom.ppf(alpha / 2., selected, .5).astype(int)
    cutoff -= binom.cdf(cutoff, selected, .5) > alpha / 2.
    rejection = (binom.cdf(cutoff, selected, selected_label_probability)
                 + binom.sf(selected - cutoff - 1, selected, selected_label_probability))
    return float(binom.pmf(selected, draws, selected_probability) @ rejection)
