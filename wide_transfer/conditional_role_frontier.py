"""Bound all reassignment rates over a frozen pre-action evidence rule."""

import argparse
from collections import Counter
from pathlib import Path

from scipy.optimize import brentq

from confirmatory.study import write_csv
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.reset_role_diagnostics import paired_sources
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


CATEGORIES = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2))


def loss_probabilities(low, high):
    """Conditional operational loss probabilities for the six possible raw paths."""
    if not 0 <= low <= 1 or not 0 <= high <= 1:
        raise ValueError("provide valid assignment probabilities")
    return tuple(1. - (1. - low) ** a * (1. - high) ** b for a, b in CATEGORIES)


def endpoint(values, lower, upper, *, maximize):
    """Extremize a mean over simultaneous category bounds and total mass one."""
    weights = list(lower)
    remaining = 1. - sum(weights)
    ordered = sorted(range(len(values)), key=values.__getitem__, reverse=maximize)
    for index in ordered:
        assigned = min(max(0., remaining), upper[index] - lower[index])
        weights[index] += assigned
        remaining -= assigned
    if abs(remaining) > 1e-12:
        raise ValueError("the supplied category bounds do not cover a distribution")
    return sum(weight * value for weight, value in zip(weights, values, strict=True))


def duty_limit(low, intervals, maximize):
    lower, upper = intervals

    def gap(high):
        return endpoint(loss_probabilities(low, high), lower, upper, maximize=maximize) - .05

    if gap(0.) > 0.:
        return None
    return 1. if gap(1.) <= 0. else brentq(gap, 0., 1.)


def report(source, output):
    grouped = {}
    for (family, _), pair in paired_sources(source).items():
        for regime, row in pair.items():
            grouped.setdefault((family, regime), []).append(row)
    tail = .05 / (2 * len(CATEGORIES) * len(PHASES) * len(grouped))
    results = []
    for (family, regime), rows in sorted(grouped.items()):
        n = len(rows)
        roles = [row["learned"]["roles"][ARMS[1]] for row in rows]
        monitored = sum(row["learned"]["shadow_episodes"] for row in rows)
        rates = sum(role["assignment_total"] for role in roles) / monitored if monitored else 0.
        eligible = min(1., max(0., (rates - LIVE_PROBABILITY) / (HIGH_PROBABILITY - LIVE_PROBABILITY)))
        for index, phase in enumerate(PHASES):
            observed = [tuple(p for time, p in role["raw_losses"] if time <= row["clocks"][index])
                        for row, role in zip(rows, roles, strict=True)]
            counts = Counter((trace.count(LIVE_PROBABILITY), trace.count(HIGH_PROBABILITY)) for trace in observed)
            if any(key not in CATEGORIES for key in counts) or any(not set(trace) <= {LIVE_PROBABILITY, HIGH_PROBABILITY}
                                                                 for trace in observed):
                raise ValueError("the trace contains an unregistered loss or assignment")
            intervals = (tuple(lower_event(counts[key], n, tail) for key in CATEGORIES),
                         tuple(upper_binomial(counts[key], n, tail) for key in CATEGORIES))
            supported = duty_limit(LIVE_PROBABILITY, intervals, True)
            not_excluded = duty_limit(LIVE_PROBABILITY, intervals, False)
            values = loss_probabilities(LIVE_PROBABILITY, HIGH_PROBABILITY)
            results.append(dict(family=family, regime=regime, phase=phase, draws=n, high_eligible_shadow_fraction=eligible,
                                any_high_role_loss_draws=sum(counts[key] for key in CATEGORIES if key[1]),
                                high_assignment_supported=supported, high_assignment_not_excluded=not_excluded,
                                average_assignment_supported=LIVE_PROBABILITY + (supported - LIVE_PROBABILITY) * eligible
                                if supported is not None else None,
                                harm_lower_at_registered_high=endpoint(values, *intervals, maximize=False),
                                harm_upper_at_registered_high=endpoint(values, *intervals, maximize=True)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
