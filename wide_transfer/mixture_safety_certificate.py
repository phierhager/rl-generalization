"""Test a decision-specific reset-mixture model and bound service gain and harm."""

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import inf, log, nextafter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from wide_transfer.challenge_lease_bound import lease_upper
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class Certificate:
    compatible: bool
    gain_lower: float | None = None
    episode_harm_upper: float | None = None
    lease_harm_upper: float | None = None
    approved: bool = False


def dual_lower(objective, constraints, limits, bounds, answer):
    """Recheck a conservative objective lower bound from the solver's dual weights."""
    multipliers = [Fraction(float(min(0., value))) for value in answer.ineqlin.marginals]
    value = sum(weight * Fraction(float(limit)) for weight, limit in zip(multipliers, limits, strict=True))
    for index, (lower, upper) in enumerate(bounds):
        column = constraints[:, index]
        residual = Fraction(float(objective[index])) - sum(
            weight * Fraction(float(entry)) for weight, entry in zip(multipliers, column, strict=True))
        value += min(residual * Fraction(lower), residual * Fraction(upper))
    return nextafter(float(value), -inf)


def certificate(ordinary, modes, samples, baseline, lease, *, alpha=.05, role=.95, risk=.05,
                harm_limits=None, mode_error=0., ordinary_error=0.):
    """Use fixed reset weights and fresh outcomes from a single frozen policy.

    Each mode's outcome law lies within its declared total variation radius
    of the same mixture of stratum laws. Ordinary service has its own radius.
    Any supplied stratum harm limit needs separate justification. A feasible
    region may contain several return laws and does not assert model correctness.
    """
    ordinary, modes = np.asarray(ordinary, dtype=float), np.asarray(modes, dtype=float)
    if (ordinary.ndim != 1 or not ordinary.size or modes.ndim != 2 or not len(modes) or modes.shape[1] != ordinary.size
            or any(np.any(~np.isfinite(x) | (x < 0.) | (x > 1.)) for x in (ordinary, modes))
            or not np.isclose(ordinary.sum(), 1., rtol=0., atol=1e-12)
            or not np.allclose(modes.sum(axis=1), 1., rtol=0., atol=1e-12)
            or not 0 <= baseline <= 1 or not 0 < alpha < 1 or not 0 <= ordinary_error <= 1
            or type(lease) is not int or lease < 1 or not 0 <= role <= 1 or not 0 < risk < 1):
        raise ValueError('provide valid fixed reset mixtures, an error allowance, and a service lease')
    returns = [np.asarray(values, dtype=float) for values in samples]
    mode_error = np.broadcast_to(np.asarray(mode_error, dtype=float), (len(modes),))
    harm_limits = np.ones(ordinary.size) if harm_limits is None else np.asarray(harm_limits, dtype=float)
    if (len(returns) != len(modes) or any(x.ndim != 1 or not x.size or np.any(~np.isfinite(x) | (x < 0.) | (x > 1.))
                                         for x in returns)
            or harm_limits.shape != ordinary.shape
            or any(np.any(~np.isfinite(x) | (x < 0.) | (x > 1.)) for x in (mode_error, harm_limits))):
        raise ValueError('provide complete raw outcomes and valid structural allowances')

    tail = alpha / (4 * len(modes))
    counts = [(np.count_nonzero(x < baseline), len(x)) for x in returns]
    harm_low = np.array([lower_event(int(lost), n, tail) for lost, n in counts])
    harm_high = np.array([upper_binomial(int(lost), n, tail) for lost, n in counts])
    observed = np.array([float(np.mean(x)) - baseline for x in returns])
    width = np.sqrt(log(1 / tail) / (2 * np.array([len(x) for x in returns])))

    zeros = np.zeros_like(modes)
    harm, gain = np.hstack((modes, zeros)), np.hstack((zeros, modes))
    identity = np.eye(len(ordinary))
    constraints = np.vstack((harm, -harm, gain, -gain,
                             np.hstack(((1 - baseline) * identity, identity)),
                             np.hstack((-baseline * identity, -identity))))
    limits = np.concatenate((harm_high + mode_error, -harm_low + mode_error,
                             observed + width + mode_error, -observed + width + mode_error,
                             np.full(ordinary.size, 1 - baseline), np.zeros(ordinary.size)))
    bounds = [(0., float(limit)) for limit in harm_limits] + [(-baseline, 1 - baseline)] * ordinary.size
    zero = np.zeros_like(ordinary)
    harm_objective, gain_objective = np.r_[-ordinary, zero], np.r_[zero, ordinary]
    worst_harm = linprog(harm_objective, A_ub=constraints, b_ub=limits, bounds=bounds, method='highs')
    if worst_harm.status == 2:
        slack_objective = np.r_[zero, zero, 1.]
        slack_constraints = np.column_stack((constraints, -np.ones(len(constraints))))
        slack_bounds = [*bounds, (0., 2.)]
        slack = linprog(slack_objective, A_ub=slack_constraints, b_ub=limits, bounds=slack_bounds, method='highs')
        if not slack.success or dual_lower(slack_objective, slack_constraints, limits, slack_bounds, slack) <= 0.:
            raise RuntimeError('could not establish inconsistency within the supplied error allowances')
        return Certificate(False)
    worst_gain = linprog(gain_objective, A_ub=constraints, b_ub=limits, bounds=bounds, method='highs')
    if not worst_harm.success or not worst_gain.success:
        raise RuntimeError(f'could not solve the identified region: {worst_harm.message}, {worst_gain.message}')
    raw = min(1., nextafter(-dual_lower(harm_objective, constraints, limits, bounds, worst_harm) + ordinary_error, inf))
    lower = max(-baseline, nextafter(dual_lower(gain_objective, constraints, limits, bounds, worst_gain) - ordinary_error, -inf))
    cumulative = lease_upper(raw, lease, role)
    return Certificate(True, lower, raw, cumulative, lower > 0 and cumulative <= risk)


def demonstration(output):
    ordinary, challenge = (.994, .006), (.55, .45)
    modes = ordinary, challenge, challenge
    steady, low, high, altered = [.75] * 192, [0.] * 5 + [.75] * 1195, [0.] * 6 + [.75] * 1194, [0.] * 160 + [.75] * 1040
    compatible = steady, low, high
    cases = (
        ('supported_low_residual', modes, compatible, (0., 1.), 0., 0.),
        ('unknown_ordinary_stratum', modes, compatible, None, 0., 0.),
        ('limited_ordinary_deviation', modes, compatible, (0., 1.), 0., .0002),
        ('excess_ordinary_deviation', modes, compatible, (0., 1.), 0., .0006),
        ('inconsistent_challenge', modes, (steady, low, altered), (0., 1.), 0., 0.),
        ('relaxed_challenge_model', modes, (steady, low, altered), (0., 1.), .10, 0.),
        ('unobserved_rare_stratum', ((1., 0.),), (steady,), (0., 1.), 0., 0.),
    )
    rows = [dict(condition=name, **asdict(certificate(ordinary, test, observed, .25, 100, harm_limits=limits,
                                                       mode_error=departure, ordinary_error=service)))
            for name, test, observed, limits, departure, service in cases]
    if [row['approved'] for row in rows] != [True, False, True, False, False, False, False]:
        raise ValueError('the fixture did not separate identified gain, inconsistency, and unsupported risk')
    if [row['compatible'] for row in rows] != [True, True, True, True, False, True, True]:
        raise ValueError('falsification must follow the declared discrepancy allowances')
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    demonstration(parser.parse_args().output)
