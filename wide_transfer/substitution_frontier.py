"""Bound policy mixtures using separately verified counts of substitutions."""

import argparse
import csv
from math import isclose
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.stats import binom


def simultaneous_bounds(probabilities, gains, harm):
    """Combine count-specific lower gain and upper harm bounds."""
    weights, gains, harm = (np.asarray(values, dtype=float) for values in (probabilities, gains, harm))
    if (weights.ndim != 1 or weights.shape != gains.shape or weights.shape != harm.shape
            or not np.isfinite([weights, gains, harm]).all() or not np.all(weights >= 0)
            or not np.all((harm >= 0) & (harm <= 1)) or not isclose(float(weights.sum()), 1.)):
        raise ValueError("provide a probability distribution and valid gain and harm bounds per count")
    deployed = weights[1:].sum()
    harm_unconditional = float(weights @ harm)
    harm_conditional = float(weights[1:] @ harm[1:] / deployed) if deployed else None
    return float(weights @ gains), harm_unconditional, harm_conditional


def independent_limit(horizon, verified, risk):
    """Maximize the independent rate when later counts can always cause harm."""
    if not 1 <= verified < horizon or not 0 < risk < 1:
        raise ValueError("the verified prefix and harm budget must be interior")

    def excess(rate):
        active = binom.sf(0, horizon, rate)
        return binom.sf(verified, horizon, rate) - risk * active if active else -risk

    return brentq(excess, 0., 1.)


def best_mixture(displacement, gains, harm, exposure, joint_harm, gain_target, risk):
    """Optimize conservative displacement with gain and conditional harm limits.

    Displacement, gain and exposure use simultaneous lower bounds. Harm and
    its intersection with exposure use simultaneous upper bounds.
    """
    displacement, gains, harm, exposure, joint_harm = (np.asarray(values, dtype=float) for values in
                                                       (displacement, gains, harm, exposure, joint_harm))
    if gains.ndim != 1 or not gains.size:
        raise ValueError("provide one gain bound per mixture component")
    simultaneous_bounds(np.full(len(gains), 1. / len(gains)), gains, harm)
    if (any(values.shape != gains.shape or not np.isfinite(values).all()
            for values in (displacement, exposure, joint_harm))
            or not np.all(displacement >= 0.) or not np.all((exposure >= 0.) & (exposure <= 1.))
            or not np.all((joint_harm >= 0.) & (joint_harm <= 1.))
            or not np.isfinite(gain_target) or not 0 <= risk <= 1):
        raise ValueError("gain and harm targets must be finite and feasible limits")
    conditional = np.minimum(harm, joint_harm) - risk * exposure
    fit = linprog(-displacement, A_ub=[-gains, harm, conditional], b_ub=[-gain_target, risk, 0.],
                  A_eq=[np.ones(len(gains))], b_eq=[1.], bounds=(0., 1.), method="highs")
    if fit.status == 2:
        return None
    if not fit.success:
        raise ValueError(f"could not solve the substitution frontier: {fit.message}")
    return fit.x


def best_count_distribution(gains, harm, gain_target, risk):
    """Maximize the expected number of scheduled slots with simultaneous risk limits."""
    gains, harm = np.asarray(gains, dtype=float), np.asarray(harm, dtype=float)
    if gains.ndim != 1 or gains.shape != harm.shape:
        raise ValueError("provide aligned gain and harm bounds per substitution count")
    counts = np.arange(len(gains))
    exposure = counts > 0
    return best_mixture(counts, gains, harm, exposure, np.where(exposure, harm, 0.), gain_target, risk)


def report(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("horizon", "last_verified_count", "schedule", "expected_slots",
                         "lower_oracle_fraction", "unconditional_harm_upper", "conditional_harm_upper"))
        for horizon in (16, 32, 64, 128):
            counts = np.arange(horizon + 1)
            for verified in (1, 2, 4, 8):
                gains = np.where(counts == 0, 0., np.where(counts <= verified, .75, -.25))
                harm = np.where(counts <= verified, 0., 1.)
                rate = independent_limit(horizon, verified, .05)
                independent = binom.pmf(counts, horizon, rate)
                checked_count = (counts == verified).astype(float)
                constrained = best_count_distribution(gains, harm, .8 * .75, .05)
                for name, weights in (("independent", independent), ("verified_count", checked_count),
                                      ("optimized_counts", constrained)):
                    gain, unconditional, conditional = simultaneous_bounds(weights, gains, harm)
                    writer.writerow((horizon, verified, name, *(f"{number:.9f}" for number in (
                        counts @ weights, gain / .75, unconditional, conditional))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
