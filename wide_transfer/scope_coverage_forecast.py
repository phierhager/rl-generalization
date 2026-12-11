"""Forecast coverage and raw harm under a finite-sample public scope fit."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class ScopeCoverage:
    acceptance: tuple[float, ...]
    exposure: float
    raw_harm: float
    conditional_harm: float | None


def forecast(exposure, conditional_harm, episodes, repeats, groups=None):
    """Evaluate an observed-scope rule for at most one new decision per episode.

    The probabilities describe a fixed candidate in one stable law. Independent
    fitting episodes admit a public key after enough benign occurrences and
    zero raw losses for that key. Optional precommitted groups share evidence.
    The result averages over repeated scope fits and fresh deployment draws.
    """
    p, h = (np.asarray(values, dtype=float) for values in (exposure, conditional_harm))
    if (p.ndim != 1 or not p.size or p.shape != h.shape or not np.all((0. <= p) & (p <= 1.))
            or not np.all((0. <= h) & (h <= 1.)) or p.sum() > 1. + 1e-12
            or type(episodes) is not int or episodes < 1 or type(repeats) is not int or repeats < 1):
        raise ValueError('provide exclusive exposure events and valid scope evidence counts')
    labels = np.arange(p.size) if groups is None else np.asarray(groups)
    if labels.shape != p.shape or labels.dtype.kind not in 'iu':
        raise ValueError('use integer labels for the precommitted groups')
    _, key = np.unique(labels, return_inverse=True)
    adverse = p * h
    safe_mass = np.bincount(key, weights=p - adverse)
    adverse_mass = np.bincount(key, weights=adverse)
    other = np.maximum(0., 1. - adverse_mass)
    conditional = np.divide(safe_mass, other, out=np.zeros_like(safe_mass), where=other > 0.)
    kept = (other ** episodes * binom.sf(repeats - 1, episodes, np.minimum(1., conditional)))[key]
    total = float(p @ kept)
    harm = float(adverse @ kept)
    return ScopeCoverage(tuple(kept.tolist()), total, harm, harm / total if total else None)
