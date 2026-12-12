"""Bound the value of two registered tasks with additional public information."""

import argparse
from decimal import Decimal
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.evidence_frontier_tasks import (
    CHARGE,
    COMPATIBLE,
    LINK_HORIZON,
    MATCHING_HORIZON,
    link_quota,
    matching_quota,
)


UNIT = 10**12
TASK_SEAL = "5331b98147081cf8184768b7b61995705aa9e78c81fef983170d41b497427c80"
CHANNELS = tuple(product((False, True), repeat=2))


def ceiling(numerator, denominator):
    return -(-numerator // denominator)


def delay_counts(steps, maximum):
    return max(0, min(steps, maximum) - 1), maximum - 1


def reservation_readouts(previous, drift, masked):
    flip, gap = (30, 20) if drift else (12, 12)
    arrivals = {}
    for mode, mode_weight in ((previous, 100 - flip), (1 - previous, flip)):
        arrivals[mode, -1] = {-1: mode_weight * gap * 100**2}
        weights = (47, 18, 35) if mode == 0 else (18, 47, 35)
        for request, weight in enumerate(weights):
            readout = ((label, 78 if label == request else 11) for label in range(3)) if masked else ((request, 100),)
            for label, emission in readout:
                arrivals.setdefault((mode, label), {})[request] = mode_weight * (100 - gap) * weight * emission
    return arrivals


def reservation_upper(law, *, horizon=MATCHING_HORIZON, capacity=(3, 3), quota=None):
    """Reveal traffic and completed outcomes early while retaining the masked quote."""
    drift, masked = law == "dynamics", law == "observation"
    choices = ((1, 0, (0,)), (0, 1, (1,)), (1, 1, (0, 1)))
    arrivals = [reservation_readouts(previous, drift, masked) for previous in (0, 1)]
    masses = [{key: sum(weights.values()) for key, weights in observed.items()} for observed in arrivals]

    @cache
    def expect(steps, free0, free1, need, previous):
        if not any(need):
            return UNIT
        if sum(need) > min(free0 + free1, steps - 1):
            return 0
        total = sum(weight * value(steps, free0, free1, need, mode, label, previous)
                    for (mode, label), weight in masses[previous].items())
        return ceiling(total, 100**4)

    @cache
    def value(steps, free0, free1, need, mode, label, previous):
        best = expect(steps - 1, free0, free1, need, mode)
        if label < 0:
            return best
        timely, delays = delay_counts(steps, 5 if drift else 4)
        for cost0, cost1, pools in choices:
            if free0 < cost0 or free1 < cost1:
                continue
            remaining = steps - 1, free0 - cost0, free1 - cost1
            failed = expect(*remaining, need, mode)
            reliability = 98 if cost0 + cost1 == 2 else (87 if drift else 96)
            improvement = 0
            for request, weight in arrivals[previous][mode, label].items():
                if not need[request] or not any(pool in COMPATIBLE[request] for pool in pools):
                    continue
                filled = tuple(left - (request == kind) for kind, left in enumerate(need))
                improvement += weight * (expect(*remaining, filled, mode) - failed)
            result = failed + ceiling(timely * reliability * improvement, delays * 100 * masses[previous][mode, label])
            best = max(best, result)
        return best

    require = matching_quota(law) if quota is None else quota
    bound = ceiling(sum(expect(horizon - 1, *capacity, require, previous) for previous in (0, 1)), 2)
    expect.cache_clear()
    value.cache_clear()
    return bound


def erasure_upper(law, *, horizon=LINK_HORIZON, energy=CHARGE, quota=None):
    """Reveal channel quality and whether each packet will arrive before cutoff."""
    drift = law == "dynamics"
    flip = 29 if drift else 13
    transitions = {old: tuple((new, (flip if old[0] != new[0] else 100 - flip)
                               * (flip if old[1] != new[1] else 100 - flip)) for new in CHANNELS) for old in CHANNELS}

    @cache
    def expect(steps, charge, need0, need1, clear):
        if need0 == need1 == 0:
            return UNIT
        if need0 + need1 > min(charge, steps - 1):
            return 0
        return ceiling(sum(weight * value(steps, charge, need0, need1, later)
                           for later, weight in transitions[clear]), 100**2)

    @cache
    def value(steps, charge, need0, need1, clear):
        if need0 + need1 > min(charge, steps - 1):
            return 0
        timely, delays = delay_counts(steps, 5 if drift else 4)
        p0, p1 = (91 if good else (25 if drift else 18) for good in clear)
        options = [(1, 100 * max(p0, p1))]
        if charge >= 2:
            options.append((2, 100**2 - (100 - p0) * (100 - p1)))
        best = expect(steps - 1, charge, need0, need1, clear)
        for cost, probability in options:
            remaining = steps - 1, charge - cost
            failed = expect(*remaining, need0, need1, clear)
            for filled in ((need0 - 1, need1), (need0, need1 - 1)):
                if min(filled) < 0:
                    continue
                improvement = expect(*remaining, *filled, clear) - failed
                result = failed + ceiling(timely * probability * improvement, delays * 100**2)
                best = max(best, result)
        return best

    require = link_quota(law) if quota is None else quota
    bound = ceiling(sum(value(horizon - 1, energy, *require, clear) for clear in CHANNELS), 4)
    expect.cache_clear()
    value.cache_clear()
    return bound


def study(output):
    if design.lock() != TASK_SEAL:
        raise ValueError("the oracle calculation needs the original task laws")
    simplest_match = reservation_upper("stationary", horizon=3, capacity=(1, 0), quota=(1, 0, 0))
    exact_match = Fraction(65 * 88 * 96, 200 * 100**2 * 3)
    simplest_link = erasure_upper("stationary", horizon=3, energy=1, quota=(1, 0))
    exact_link = Fraction(3 * 91 + 18, 4 * 100 * 3)
    if any(not 0 <= Fraction(computed, UNIT) - exact <= Fraction(6, UNIT)
           for computed, exact in ((simplest_match, exact_match), (simplest_link, exact_link))):
        raise ValueError("the oracle relaxations failed a short-horizon calculation")

    models = {"perishable_reservation_matching": reservation_upper, "delayed_erasure_link": erasure_upper}
    rows = []
    for family, bound in models.items():
        for law in design.regimes(family):
            success = bound(law)
            if not 0 <= success <= UNIT:
                raise ValueError("an oracle probability exceeded its range")
            rows.append(dict(family=family, regime=law, oracle_upper=Decimal(UNIT + 3 * success) / (4 * UNIT),
                             success_upper=Decimal(success) / UNIT, below_primary_80=100 * success < 80 * UNIT,
                             below_primary_90=100 * success < 90 * UNIT))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    study(parser.parse_args().output)
