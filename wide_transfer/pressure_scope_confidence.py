"""Propagate a paired scope audit's unresolved mass into a service risk bound."""

from itertools import product

from wide_transfer.study import upper_binomial


def expanded_vertices(accepted, allowed, unsupported_upper):
    """Include every hazard mixture with at most the stated mass outside scope."""
    if not 0 <= unsupported_upper <= 1:
        raise ValueError('unresolved directional mass must be a probability')
    accepted, allowed = set(map(tuple, accepted)), set(map(tuple, allowed))
    if not accepted or not accepted <= allowed:
        raise ValueError('the declared scope must be a nonempty subset of permitted directions')
    outside = allowed - accepted
    expanded = {tuple((1.-unsupported_upper)*known + unsupported_upper*other
                      for known, other in zip(inside, unseen, strict=True))
                for inside, unseen in product(accepted, outside)}
    return tuple(sorted(accepted | expanded))


def confidence_vertices(accepted, allowed, observed, tail):
    """Use independent matched resets where every stratum outcome is observed."""
    accepted, allowed = set(map(tuple, accepted)), set(map(tuple, allowed))
    observed = tuple(map(tuple, observed))
    if not observed or not set(observed) <= allowed:
        raise ValueError('use complete matched resets within the independently allowed directions')
    missing = sum(pattern not in accepted for pattern in observed)
    upper = upper_binomial(missing, len(observed), tail)
    return missing, upper, expanded_vertices(accepted, allowed, upper)
