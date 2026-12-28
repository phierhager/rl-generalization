"""Closed form of the joint KL relaxation for the symmetric specialist family."""
import math


def bernoulli_kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def specialist_bound(m, eta, rho, p1, p0, cost=1.):
    """Theorem 3, including both asymmetric information regimes and high gains.

    This is the relaxation value, not the achievable adaptive budget. With
    finite, full-support probes, positive gain at rho=0 or perfect gain is
    impossible in this family (the release laws would have disjoint support).
    """
    if m < 3 or not 0 <= eta <= 1 or not 0 <= rho <= 1 or cost <= 0:
        raise ValueError('require m>=3, eta and rho in [0,1], and positive cost')
    if not (0 < p1 < 1 and 0 < p0 < 1 and p1 != p0):
        raise ValueError('distinct Bernoulli means with full support required')
    if eta == 0:
        return 0.
    if eta == 1 or rho == 0:
        return math.inf
    theta = min(rho, 1 / m, (1 - eta) / 2)
    if theta == 1 / m:
        return 0.
    c = eta / (1 - 2 * theta)
    d = c * theta
    s = c * (1 - theta) / (m - 1)
    information = max(bernoulli_kl(p1, p0), bernoulli_kl(p0, p1) / (m - 1))
    return cost * (s - d) * math.log(s / d) / information
