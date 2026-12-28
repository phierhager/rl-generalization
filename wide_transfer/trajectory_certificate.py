"""Certify gain using factual trajectory overlap and a bounded missing return."""

from dataclasses import dataclass

import numpy as np

from online_split_audit import lower_mean


@dataclass(frozen=True)
class TrajectoryCertificate:
    mean_covered_mass: float
    covered_mass_lower: float
    gain_lower: float
    harm_upper: float


def certify(payouts, matches, behavior_probabilities, reference, minimum, cap, tail):
    """Use independent logs with known probabilities for their observed action paths.

    The fixed candidate is deterministic and matches a log only if it would
    take its complete action path. Payouts lie in [minimum, 1], and reference
    is the constant reference payout. Tail is the error allowance per bound.
    """
    payouts = np.asarray(payouts, dtype=float)
    matches = np.asarray(matches)
    probabilities = np.asarray(behavior_probabilities, dtype=float)
    if (payouts.ndim != 1 or payouts.shape != matches.shape or payouts.shape != probabilities.shape
            or payouts.size == 0 or matches.dtype.kind != "b"):
        raise ValueError("provide one match and path probability per logged payout")
    if (not 0 <= minimum <= reference < 1 or not 1 <= cap < np.inf or not 0 < tail < 1
            or not np.all((payouts >= minimum) & (payouts <= 1))
            or not np.all((probabilities > 0) & (probabilities <= 1))):
        raise ValueError("the log or certificate assumptions are outside their bounded range")

    weights = np.where(matches, 1 / np.maximum(probabilities, 1 / cap), 0.0)
    normalized = weights / cap
    coverage = min(1.0, cap * lower_mean(normalized, tail))
    gain = (1 - minimum) * cap * lower_mean(normalized * (payouts - minimum) / (1 - minimum), tail)
    safe_mass = 1.0
    if minimum < reference:
        safe = payouts >= reference
        safe_mass = lower_mean(matches & safe, tail if cap == 1 else tail / 2)
        if cap > 1:
            safe_mass = max(safe_mass, cap * lower_mean(normalized * safe, tail / 2))
    return TrajectoryCertificate(float(weights.mean()), coverage, min(1.0, gain + minimum) - reference,
                                 1.0 - min(1.0, safe_mass))
